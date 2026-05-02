import asyncio
import base64
import io
import logging
import os
import threading
import wave
from typing import AsyncGenerator

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from groq import Groq
from sarvamai import AsyncSarvamAI, AudioOutput, EventResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

SARVAM_API_KEY = os.environ.get("SARVAM_API_KEY")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

SILENCE_THRESHOLD = 1.2   # seconds of silence before triggering AI
MAX_HISTORY_TURNS = 10     # keep last N user+assistant pairs

app = FastAPI()


# ── helpers ────────────────────────────────────────────────────────────────────

def pcm_to_wav_bytes(pcm_data: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_data)
    return buf.getvalue()


async def iter_groq_stream(stream, loop: asyncio.AbstractEventLoop) -> AsyncGenerator[str, None]:
    """Iterate a synchronous Groq stream in a background thread, yielding deltas."""
    q: asyncio.Queue[str | None] = asyncio.Queue()

    def producer():
        try:
            for chunk in stream:
                delta = chunk.choices[0].delta.content or ""
                if delta:
                    loop.call_soon_threadsafe(q.put_nowait, delta)
        except Exception as exc:
            log.exception("Groq stream error: %s", exc)
        finally:
            loop.call_soon_threadsafe(q.put_nowait, None)

    t = threading.Thread(target=producer, daemon=True)
    t.start()

    while True:
        item = await q.get()
        if item is None:
            break
        yield item

    t.join(timeout=5)


# ── filler detection ───────────────────────────────────────────────────────────

FILLER_WORDS = {
    "hmm", "hm", "hmm.", "hm.", "um", "uh", "ah", "oh", "er",
    "umm", "uhh", "ahh", "huh", "yeah", "okay", "ok",
    # Hindi fillers that STT commonly returns
    "हम्म", "अम्म", "हाँ",
}

def is_filler(text: str) -> bool:
    return text.strip().lower().rstrip(".,!?…") in FILLER_WORDS


# ── conversation state ─────────────────────────────────────────────────────────

LANG_NAMES: dict[str, str] = {
    "hi-IN": "Hindi",
    "en-IN": "English",
    "bn-IN": "Bengali",
    "ta-IN": "Tamil",
    "te-IN": "Telugu",
    "kn-IN": "Kannada",
    "ml-IN": "Malayalam",
    "mr-IN": "Marathi",
    "gu-IN": "Gujarati",
    "pa-IN": "Punjabi",
    "od-IN": "Odia",
}

# Default TTS speaker per language; add more as needed
LANG_SPEAKERS: dict[str, str] = {
    "hi-IN": "shubh",
    "en-IN": "shubh",
}
DEFAULT_SPEAKER = "shubh"


class ConversationState:
    def __init__(self):
        self._parts: list[str] = []
        self.history: list[dict] = []
        self.language: str = "hi-IN"   # updated from each STT response

    def add_partial(self, text: str, language_code: str):
        self._parts.append(text)
        if language_code:
            self.language = language_code

    def consume(self) -> str:
        text = " ".join(self._parts).strip()
        self._parts.clear()
        return text

    def clear(self):
        self._parts.clear()

    def push(self, role: str, content: str):
        self.history.append({"role": role, "content": content})
        if len(self.history) > MAX_HISTORY_TURNS * 2:
            self.history = self.history[-(MAX_HISTORY_TURNS * 2):]

    def messages(self, user_text: str) -> list[dict]:
        lang_name = LANG_NAMES.get(self.language, "the same language the user spoke in")
        return [
            {
                "role": "system",
                "content": (
                    "You are a helpful, concise voice assistant. "
                    f"The user just spoke in {lang_name}. "
                    f"Reply in {lang_name}. "
                    "Keep answers to 2-3 sentences maximum — this is a voice conversation. "
                    "The input is a voice transcript and may contain mis-heard proper nouns "
                    "(e.g. 'Ram aur manujan' likely means 'Ramanujan'). "
                    "Pick the most likely meaning and answer directly. Never second-guess yourself in your response."
                ),
            },
            *self.history,
            {"role": "user", "content": user_text},
        ]


# ── WebSocket endpoint ─────────────────────────────────────────────────────────

@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    log.info("✅ Client connected")

    sarvam = AsyncSarvamAI(api_subscription_key=SARVAM_API_KEY)
    groq_client = Groq(api_key=GROQ_API_KEY)
    state = ConversationState()
    loop = asyncio.get_event_loop()

    audio_queue: asyncio.Queue[bytes] = asyncio.Queue()
    tts_task: asyncio.Task | None = None
    silence_timer: asyncio.Task | None = None
    bg_tasks: list[asyncio.Task] = []

    async def _cancel(task: asyncio.Task | None):
        if task and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass

    try:
        async with sarvam.speech_to_text_streaming.connect(
            model="saaras:v3",
            mode="transcribe",
            language_code="hi-IN",
            vad_signals=True,
            high_vad_sensitivity=True,
            flush_signal=True,
        ) as stt_ws:
            log.info("🎤 STT stream connected")

            # ── receive raw PCM from browser ──────────────────────────────────
            async def receive_audio():
                try:
                    while True:
                        chunk = await ws.receive_bytes()
                        await audio_queue.put(chunk)
                except (asyncio.CancelledError, WebSocketDisconnect):
                    pass

            # ── forward buffered PCM → Sarvam STT ────────────────────────────
            async def send_audio():
                buffer = b""
                try:
                    while True:
                        chunk = await audio_queue.get()
                        buffer += chunk

                        if len(buffer) < 32000:
                            continue

                        wav_bytes = pcm_to_wav_bytes(buffer)
                        audio_b64 = base64.b64encode(wav_bytes).decode()
                        await stt_ws.transcribe(
                            audio=audio_b64,
                            encoding="audio/wav",
                            sample_rate=16000,
                        )
                        await stt_ws.flush()
                        buffer = b""
                except asyncio.CancelledError:
                    pass

            # ── fire AI after silence ────────────────────────────────────────
            async def trigger_after_silence():
                nonlocal tts_task
                await asyncio.sleep(SILENCE_THRESHOLD)

                utterance = state.consume()
                if not utterance:
                    return

                log.info("🚀 Final utterance: %s", utterance)
                await ws.send_json({"type": "transcript_final", "text": utterance})

                tts_task = asyncio.create_task(
                    handle_ai(ws, sarvam, groq_client, state, loop, utterance)
                )

            # ── process Sarvam STT events + transcripts ───────────────────────
            async def receive_stt():
                nonlocal tts_task, silence_timer
                try:
                    async for msg in stt_ws:
                        log.debug("📩 %s", msg)

                        if msg.type == "events":
                            signal = msg.data.signal_type

                            if signal == "START_SPEECH":
                                log.info("🟢 Speech started")
                                await _cancel(silence_timer)

                                # interrupt ongoing TTS
                                if tts_task and not tts_task.done():
                                    await _cancel(tts_task)
                                    tts_task = None
                                    await ws.send_json({"type": "interrupt"})

                                # discard stale partial text from before interruption
                                state.clear()

                            elif signal == "END_SPEECH":
                                log.info("🔴 Speech paused")
                                await _cancel(silence_timer)
                                silence_timer = asyncio.create_task(trigger_after_silence())

                        elif msg.type == "data":
                            # Sarvam STT returns type='data', field is .transcript
                            transcript = (msg.data.transcript or "").strip()
                            lang = msg.data.language_code or ""
                            if not transcript:
                                continue

                            if is_filler(transcript):
                                # discard everything accumulated so far and
                                # cancel the pending silence timer so it doesn't
                                # fire with stale text — wait for real speech next
                                log.info("🗑️ Filler discarded: %s", transcript)
                                state.clear()
                                await _cancel(silence_timer)
                                silence_timer = None
                            else:
                                log.info("🧠 Transcript [%s]: %s", lang, transcript)
                                state.add_partial(transcript, lang)
                                await ws.send_json({"type": "transcript", "text": transcript})

                except asyncio.CancelledError:
                    pass

            bg_tasks = [
                asyncio.create_task(receive_audio()),
                asyncio.create_task(send_audio()),
                asyncio.create_task(receive_stt()),
            ]
            await asyncio.gather(*bg_tasks)

    except WebSocketDisconnect:
        log.info("❌ Client disconnected")
    except Exception as e:
        log.exception("🔥 Unexpected error: %s", e)
    finally:
        for t in bg_tasks:
            await _cancel(t)
        await _cancel(tts_task)
        await _cancel(silence_timer)
        log.info("🧹 Session cleaned up")


# ── AI response + TTS streaming ────────────────────────────────────────────────

async def handle_ai(
    ws: WebSocket,
    sarvam: AsyncSarvamAI,
    groq_client: Groq,
    state: ConversationState,
    loop: asyncio.AbstractEventLoop,
    user_text: str,
):
    log.info("🤖 AI generating for: %s", user_text)

    try:
        async with sarvam.text_to_speech_streaming.connect(
            model="bulbul:v3",
            send_completion_event=True,
        ) as tts_ws:

            speaker = LANG_SPEAKERS.get(state.language, DEFAULT_SPEAKER)
            await tts_ws.configure(
                target_language_code=state.language,
                speaker=speaker,
                pace=0.85,
            )

            tts_done = asyncio.Event()

            async def tts_listener():
                try:
                    async for msg in tts_ws:
                        if isinstance(msg, AudioOutput):
                            audio = base64.b64decode(msg.data.audio)
                            await ws.send_bytes(audio)
                        elif isinstance(msg, EventResponse):
                            # log the raw event so we can see the real event_type value
                            log.info("🔔 TTS event: %s", msg)
                            tts_done.set()   # any EventResponse means TTS is done
                            break
                except asyncio.CancelledError:
                    pass
                finally:
                    tts_done.set()   # guarantee the event is set even on error/disconnect

            listen_task = asyncio.create_task(tts_listener())

            # create Groq stream
            messages = state.messages(user_text)
            stream = await asyncio.to_thread(
                groq_client.chat.completions.create,
                model="llama-3.3-70b-versatile",
                messages=messages,
                stream=True,
                temperature=0.7,
                max_tokens=150,
            )

            full_response = ""
            tts_buffer = ""

            async for delta in iter_groq_stream(stream, loop):
                log.debug("📥 Groq delta: %s", delta)
                full_response += delta
                tts_buffer += delta

                if any(c in tts_buffer for c in ".?!\n") or len(tts_buffer) >= 80:
                    await tts_ws.convert(tts_buffer)
                    tts_buffer = ""

            if tts_buffer:
                await tts_ws.convert(tts_buffer)

            await tts_ws.flush()

            state.push("user", user_text)
            state.push("assistant", full_response)
            log.info("🤖 Full response: %s", full_response)

            # wait for TTS to finish, but never hang forever
            try:
                await asyncio.wait_for(tts_done.wait(), timeout=30.0)
            except asyncio.TimeoutError:
                log.warning("⚠️ TTS done event timed out — forcing ai_done")

            listen_task.cancel()
            try:
                await listen_task
            except (asyncio.CancelledError, Exception):
                pass

            await ws.send_json({"type": "ai_done"})

    except asyncio.CancelledError:
        log.info("⛔ AI/TTS cancelled (user interrupted)")
        raise
    except Exception as e:
        log.exception("🔥 handle_ai error: %s", e)
