import base64
import json
import os
from typing import Iterable, Optional

import requests
from flask import Flask, Response, jsonify, render_template_string, request

try:
    import ollama  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    ollama = None  # type: ignore

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB uploads

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5vl")

# Keep the Python client in sync with the configured host if the user overrides it.
os.environ.setdefault("OLLAMA_HOST", OLLAMA_URL)


class StreamAttemptFailed(RuntimeError):
    """Raised when a streaming strategy fails before producing output."""


def _clean_base64(data: Optional[str]) -> Optional[str]:
    """Return a raw base64 string regardless of whether a data URI was provided."""
    if not data:
        return None
    if "," in data:
        data = data.split(",", 1)[1]
    data = data.strip()
    return data or None


def _file_storage_to_base64(file_storage) -> Optional[str]:
    if not file_storage:
        return None
    contents = file_storage.read()
    if not contents:
        return None
    return base64.b64encode(contents).decode("utf-8")


def build_prompt(description: str) -> str:
    base_instructions = (
        "You are an expert agronomist helping farmers troubleshoot their fields. "
        "Carefully study the provided description and image (if any). "
        "Summarize what you observe, identify crop health issues, and recommend actionable steps. "
        "Focus on practical agriculture guidance."
    )
    user_description = description.strip() or "No textual description was supplied."
    return f"{base_instructions}\n\nField notes:\n{user_description}\n"


def _post_ollama(endpoint: str, payload: dict) -> dict:
    response = requests.post(
        f"{OLLAMA_URL}/api/{endpoint}",
        json=payload,
        timeout=120,
    )
    response.raise_for_status()
    return response.json()


def _python_stream_chunks(prompt: str, image_base64: Optional[str]) -> Iterable[str]:
    if ollama is None:
        raise StreamAttemptFailed("The 'ollama' Python package is not installed.")
    kwargs = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": True,
        "host": OLLAMA_URL,
    }
    if image_base64:
        kwargs["images"] = [image_base64]
    try:
        stream = ollama.generate(**kwargs)  # type: ignore[attr-defined]
    except Exception as exc:  # pragma: no cover - optional dependency path
        raise StreamAttemptFailed(str(exc)) from exc

    produced = False
    for chunk in stream:
        text = (chunk or {}).get("response")
        if text:
            produced = True
            yield text
    if not produced:
        raise StreamAttemptFailed("Python client streaming returned no data.")


def _http_stream_chunks(prompt: str, image_base64: Optional[str]) -> Iterable[str]:
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": True,
    }
    if image_base64:
        payload["images"] = [image_base64]

    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json=payload,
            stream=True,
            timeout=120,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise StreamAttemptFailed(str(exc)) from exc

    produced = False
    try:
        for line in response.iter_lines(decode_unicode=True):
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = data.get("response")
            if text:
                produced = True
                yield text
            if data.get("done"):
                break
    finally:
        response.close()

    if not produced:
        raise StreamAttemptFailed("HTTP streaming returned no data.")


def _python_blocking_chunks(
    prompt: str, image_base64: Optional[str]
) -> Iterable[str]:
    if ollama is None:
        raise StreamAttemptFailed("The 'ollama' Python package is not installed.")
    kwargs = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "host": OLLAMA_URL,
    }
    if image_base64:
        kwargs["images"] = [image_base64]
    try:
        data = ollama.generate(**kwargs)  # type: ignore[attr-defined]
    except Exception as exc:
        raise StreamAttemptFailed(str(exc)) from exc

    text = (data or {}).get("response") or ""
    text = text.strip()
    if not text:
        raise StreamAttemptFailed("Python client returned an empty response.")
    yield text


def _http_blocking_chunks(prompt: str, image_base64: Optional[str]) -> Iterable[str]:
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
    }
    if image_base64:
        payload["images"] = [image_base64]
    data = _post_ollama("generate", payload)
    text = (data or {}).get("response") or ""
    text = text.strip()
    if not text:
        raise StreamAttemptFailed("HTTP fallback returned an empty response.")
    yield text


def _model_chunks(prompt: str, image_base64: Optional[str]) -> Iterable[str]:
    attempts = (
        _python_stream_chunks,
        _http_stream_chunks,
        _python_blocking_chunks,
        _http_blocking_chunks,
    )
    last_error: Optional[Exception] = None
    for attempt in attempts:
        try:
            yield from attempt(prompt, image_base64)
            return
        except StreamAttemptFailed as exc:
            last_error = exc
            continue
    if last_error:
        raise StreamAttemptFailed(str(last_error))
    raise StreamAttemptFailed("All streaming attempts failed unexpectedly.")


def query_ollama(description: str, image_base64: Optional[str]) -> str:
    prompt = build_prompt(description)
    pieces: list[str] = []
    for chunk in _model_chunks(prompt, image_base64):
        pieces.append(chunk)
    result = "".join(pieces).strip()
    if not result:
        raise StreamAttemptFailed("Model responded with an empty message.")
    return result


def _extract_payload() -> tuple[str, Optional[str]]:
    if request.is_json:
        payload = request.get_json(silent=True) or {}
        description = (payload.get("description") or "").strip()
        image_base64 = _clean_base64(payload.get("image_base64"))
    else:
        description = (request.form.get("description") or "").strip()
        image_base64 = _file_storage_to_base64(request.files.get("image"))

    if not description and not image_base64:
        raise ValueError("Submit at least a description or an image.")
    return description, image_base64


@app.post("/api/analyze")
def api_analyze():
    try:
        description, image_base64 = _extract_payload()
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    try:
        result = query_ollama(description, image_base64)
    except (requests.RequestException, StreamAttemptFailed) as exc:
        app.logger.exception("Failed to contact Ollama at %s", OLLAMA_URL)
        return (
            jsonify(
                {
                    "error": "Could not reach Ollama. Make sure it is running locally.",
                    "details": str(exc),
                }
            ),
            502,
        )

    return jsonify(
        {
            "result": result or "Model responded with an empty message.",
            "model": OLLAMA_MODEL,
            "used_image": bool(image_base64),
        }
    )


@app.post("/api/analyze/stream")
def api_analyze_stream():
    try:
        description, image_base64 = _extract_payload()
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    prompt = build_prompt(description)

    def event_stream():
        yield json.dumps(
            {
                "event": "start",
                "model": OLLAMA_MODEL,
                "used_image": bool(image_base64),
            }
        ) + "\n"

        chunks: list[str] = []
        try:
            for piece in _model_chunks(prompt, image_base64):
                chunks.append(piece)
                yield json.dumps({"event": "chunk", "text": piece}) + "\n"
        except StreamAttemptFailed as exc:
            yield json.dumps({"event": "error", "message": str(exc)}) + "\n"
            return
        except requests.RequestException as exc:
            app.logger.exception("Streaming request to Ollama failed.")
            yield json.dumps({"event": "error", "message": str(exc)}) + "\n"
            return

        full_text = "".join(chunks).strip()
        yield json.dumps({"event": "end", "text": full_text}) + "\n"

    return Response(event_stream(), mimetype="application/x-ndjson")


@app.get("/")
def index():
    return render_template_string(
        """
        <!doctype html>
        <html lang="en">
        <head>
            <meta charset="utf-8">
            <meta name="viewport" content="width=device-width, initial-scale=1">
            <title>Agriculture Visual Analyzer</title>
            <style>
                :root {
                    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
                    color: #0b1523;
                    background: linear-gradient(135deg, #f5f7ff, #e0f7f4);
                }
                * {
                    box-sizing: border-box;
                }
                body {
                    margin: 0;
                    min-height: 100vh;
                    padding: 2.5rem;
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    background: inherit;
                }
                main {
                    width: min(1200px, 100%);
                    background: rgba(255, 255, 255, 0.95);
                    border-radius: 24px;
                    padding: 2rem;
                    display: flex;
                    flex-direction: column;
                    gap: 1.5rem;
                    box-shadow: 0 35px 75px rgba(15, 23, 42, 0.2);
                    backdrop-filter: blur(12px);
                }
                .app-header {
                    display: flex;
                    justify-content: space-between;
                    align-items: flex-start;
                    gap: 1.5rem;
                    flex-wrap: wrap;
                }
                .eyebrow {
                    text-transform: uppercase;
                    letter-spacing: 0.2em;
                    font-size: 0.75rem;
                    color: #0f9d58;
                    margin: 0 0 0.3rem;
                    font-weight: 600;
                }
                h1 {
                    margin: 0;
                    font-size: clamp(1.8rem, 3vw, 2.4rem);
                }
                .subtitle {
                    margin: 0.35rem 0 0;
                    color: #475569;
                    max-width: 60ch;
                }
                .model-pill {
                    background: #0f9d58;
                    color: #fff;
                    padding: 0.5rem 1.2rem;
                    border-radius: 999px;
                    font-weight: 600;
                    box-shadow: 0 10px 20px rgba(15, 157, 88, 0.35);
                }
                .chat-window {
                    background: #0d1117;
                    border-radius: 22px;
                    padding: 1.5rem;
                    max-height: 60vh;
                    overflow-y: auto;
                    box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.05);
                }
                .message {
                    display: flex;
                    gap: 0.9rem;
                    margin-bottom: 1.25rem;
                    align-items: flex-start;
                }
                .message:last-child {
                    margin-bottom: 0;
                }
                .avatar {
                    width: 44px;
                    height: 44px;
                    border-radius: 50%;
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    font-weight: 600;
                    color: #fff;
                    background: #1f2937;
                    flex-shrink: 0;
                }
                .message.user .avatar {
                    background: #0f9d58;
                }
                .message.ai .avatar {
                    background: #2563eb;
                }
                .bubble {
                    background: #1f2735;
                    padding: 1rem 1.25rem;
                    border-radius: 18px;
                    color: #dce3f0;
                    box-shadow: 0 15px 30px rgba(0, 0, 0, 0.2);
                    max-width: 68ch;
                }
                .message.user .bubble {
                    background: #111b2d;
                    color: #f8fafc;
                }
                .bubble-text {
                    margin: 0;
                    white-space: pre-wrap;
                    line-height: 1.5;
                }
                .bubble-text.streaming {
                    position: relative;
                    padding-right: 1.5rem;
                }
                .bubble-text.streaming::after {
                    content: "";
                    position: absolute;
                    top: 50%;
                    right: 0.2rem;
                    width: 0.6rem;
                    height: 0.6rem;
                    border-radius: 50%;
                    background: #34d399;
                    transform: translateY(-50%);
                    animation: pulse 1s infinite;
                }
                @keyframes pulse {
                    0%, 100% {
                        opacity: 0.2;
                        transform: translateY(-50%) scale(0.8);
                    }
                    50% {
                        opacity: 1;
                        transform: translateY(-50%) scale(1.1);
                    }
                }
                .bubble-image {
                    margin-top: 0.75rem;
                    width: min(220px, 60vw);
                    border-radius: 16px;
                    border: 1px solid rgba(255, 255, 255, 0.12);
                    object-fit: cover;
                }
                .status-bar {
                    padding: 0.85rem 1.1rem;
                    border-radius: 12px;
                    background: #edf2ff;
                    color: #1e1b4b;
                    font-weight: 600;
                    box-shadow: inset 0 0 0 1px rgba(79, 70, 229, 0.15);
                }
                .status-bar.info {
                    background: #e0f2fe;
                    color: #0369a1;
                }
                .status-bar.success {
                    background: #dcfce7;
                    color: #166534;
                }
                .status-bar.error {
                    background: #fee2e2;
                    color: #b91c1c;
                }
                .composer {
                    display: flex;
                    flex-direction: column;
                    gap: 0.8rem;
                }
                #description {
                    border: 1px solid #d4dbe8;
                    border-radius: 18px;
                    padding: 1rem 1.25rem;
                    resize: none;
                    min-height: 110px;
                    font-size: 1rem;
                    font-family: inherit;
                    transition: border 0.2s ease, box-shadow 0.2s ease;
                }
                #description:focus {
                    outline: none;
                    border-color: #0f9d58;
                    box-shadow: 0 0 0 3px rgba(15, 157, 88, 0.15);
                }
                .controls-row {
                    display: flex;
                    flex-wrap: wrap;
                    gap: 1rem;
                    align-items: center;
                }
                .file-picker {
                    border: 1px dashed #9ca3af;
                    border-radius: 999px;
                    padding: 0.6rem 1.2rem;
                    cursor: pointer;
                    font-weight: 600;
                    color: #475569;
                    background: #f8fafc;
                    transition: color 0.2s ease, border-color 0.2s ease;
                }
                .file-picker:hover {
                    color: #0f9d58;
                    border-color: #0f9d58;
                }
                .image-preview {
                    display: flex;
                    align-items: center;
                    gap: 0.5rem;
                    border: 1px solid #e2e8f0;
                    border-radius: 999px;
                    padding: 0.25rem 0.6rem;
                    background: #fff;
                }
                .image-preview img {
                    width: 48px;
                    height: 48px;
                    border-radius: 12px;
                    object-fit: cover;
                }
                .image-preview button {
                    border: none;
                    background: transparent;
                    font-size: 1.4rem;
                    line-height: 1;
                    cursor: pointer;
                    color: #475569;
                }
                #send-btn {
                    margin-left: auto;
                    background: #0f9d58;
                    color: #fff;
                    border: none;
                    border-radius: 999px;
                    padding: 0.9rem 1.8rem;
                    font-size: 1rem;
                    font-weight: 600;
                    cursor: pointer;
                    box-shadow: 0 20px 30px rgba(15, 157, 88, 0.35);
                    transition: transform 0.2s ease, opacity 0.2s ease;
                }
                #send-btn:hover {
                    transform: translateY(-1px);
                }
                #send-btn:disabled {
                    opacity: 0.6;
                    cursor: not-allowed;
                    transform: none;
                }
                @media (max-width: 720px) {
                    body {
                        padding: 1rem;
                    }
                    .chat-window {
                        max-height: 50vh;
                    }
                    .controls-row {
                        flex-direction: column;
                        align-items: stretch;
                    }
                    #send-btn {
                        width: 100%;
                    }
                }
            </style>
        </head>
        <body>
            <main>
                <header class="app-header">
                    <div>
                        <p class="eyebrow">Qwen2.5-VL Agronomy Copilot</p>
                        <h1>Diagnose crops with a pro-grade chat workspace</h1>
                        <p class="subtitle">
                            Describe what you see, drop in a field photo, and stream insights directly from your local Ollama model.
                        </p>
                    </div>
                    <div class="model-pill">Model: {{ model }}</div>
                </header>

                <section id="chat-log" class="chat-window">
                    <div class="message ai">
                        <div class="avatar">AI</div>
                        <div class="bubble">
                            <p class="bubble-text">
                                Hi! Share any crop stress signs or upload a picture, and I’ll break down likely causes plus next steps.
                            </p>
                        </div>
                    </div>
                </section>

                <div id="status" class="status-bar">Ready when you are.</div>

                <form id="composer" class="composer" autocomplete="off">
                    <textarea
                        id="description"
                        placeholder="Example: Wheat flag leaves have brown streaks after a humid week."
                        rows="3"
                    ></textarea>
                    <div class="controls-row">
                        <label class="file-picker">
                            <input type="file" id="image" accept="image/*" hidden>
                            <span>Attach field image</span>
                        </label>
                        <div id="image-preview" class="image-preview" hidden>
                            <img id="preview-img" alt="Selected field image">
                            <button type="button" id="clear-image" aria-label="Remove image">×</button>
                        </div>
                        <button type="submit" id="send-btn">Send analysis</button>
                    </div>
                </form>
            </main>

            <script>
                const form = document.getElementById("composer");
                const descriptionInput = document.getElementById("description");
                const imageInput = document.getElementById("image");
                const sendBtn = document.getElementById("send-btn");
                const statusBar = document.getElementById("status");
                const chatLog = document.getElementById("chat-log");
                const previewWrapper = document.getElementById("image-preview");
                const previewImg = document.getElementById("preview-img");
                const clearImageBtn = document.getElementById("clear-image");

                function setStatus(message, tone = "") {
                    statusBar.textContent = message;
                    statusBar.className = `status-bar ${tone}`.trim();
                }

                function scrollChatToBottom() {
                    chatLog.scrollTop = chatLog.scrollHeight;
                }

                function fileToBase64(file) {
                    return new Promise((resolve, reject) => {
                        const reader = new FileReader();
                        reader.onload = () => resolve(reader.result);
                        reader.onerror = reject;
                        reader.readAsDataURL(file);
                    });
                }

                function createMessage(role, text, imageSrc) {
                    const container = document.createElement("div");
                    container.className = `message ${role}`;

                    const avatar = document.createElement("div");
                    avatar.className = "avatar";
                    avatar.textContent = role === "user" ? "You" : "AI";

                    const bubble = document.createElement("div");
                    bubble.className = "bubble";

                    if (text) {
                        const paragraph = document.createElement("p");
                        paragraph.className = "bubble-text";
                        paragraph.textContent = text;
                        bubble.appendChild(paragraph);
                    }

                    if (imageSrc) {
                        const img = document.createElement("img");
                        img.src = imageSrc;
                        img.alt = "Uploaded field imagery";
                        img.className = "bubble-image";
                        bubble.appendChild(img);
                    }

                    container.appendChild(avatar);
                    container.appendChild(bubble);
                    return { container, bubble };
                }

                function createAssistantStreamBubble() {
                    const { container, bubble } = createMessage("ai", "", null);
                    const textEl = document.createElement("pre");
                    textEl.className = "bubble-text streaming";
                    textEl.textContent = "Analyzing crop conditions...";
                    bubble.appendChild(textEl);

                    return {
                        container,
                        setText: (value) => {
                            textEl.textContent = value || "";
                        },
                        markComplete: () => {
                            textEl.classList.remove("streaming");
                        },
                    };
                }

                async function streamAnalysis(payload, assistantBubble) {
                    const response = await fetch("/api/analyze/stream", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify(payload),
                    });

                    if (!response.ok) {
                        let message = "Request failed";
                        try {
                            const data = await response.json();
                            message = data.error || message;
                        } catch (_) {}
                        throw new Error(message);
                    }

                    if (!response.body) {
                        throw new Error("Streaming is not supported in this browser.");
                    }

                    const reader = response.body.getReader();
                    const decoder = new TextDecoder();
                    let buffer = "";
                    let fullText = "";

                    while (true) {
                        const { value, done } = await reader.read();
                        if (done) {
                            break;
                        }
                        buffer += decoder.decode(value, { stream: true });
                        const lines = buffer.split("\\n");
                        buffer = lines.pop() || "";

                        for (const line of lines) {
                            if (!line.trim()) continue;
                            let event;
                            try {
                                event = JSON.parse(line);
                            } catch {
                                continue;
                            }
                            if (event.event === "start") {
                                setStatus(`Streaming from ${event.model}`, "info");
                                continue;
                            }
                            if (event.event === "chunk") {
                                fullText += event.text || "";
                                assistantBubble.setText(fullText);
                                continue;
                            }
                            if (event.event === "end") {
                                if (event.text) {
                                    fullText = event.text;
                                    assistantBubble.setText(fullText);
                                }
                                assistantBubble.markComplete();
                                setStatus("Response completed.", "success");
                                return fullText.trim();
                            }
                            if (event.event === "error") {
                                throw new Error(event.message || "Streaming error");
                            }
                        }
                        scrollChatToBottom();
                    }

                    assistantBubble.markComplete();
                    return fullText.trim();
                }

                imageInput.addEventListener("change", () => {
                    const file = imageInput.files[0];
                    if (!file) {
                        previewWrapper.hidden = true;
                        previewImg.src = "";
                        return;
                    }
                    fileToBase64(file).then((dataUrl) => {
                        previewWrapper.hidden = false;
                        previewImg.src = dataUrl;
                    });
                });

                clearImageBtn.addEventListener("click", () => {
                    imageInput.value = "";
                    previewWrapper.hidden = true;
                    previewImg.src = "";
                });

                form.addEventListener("submit", async (event) => {
                    event.preventDefault();
                    const description = descriptionInput.value.trim();
                    const file = imageInput.files[0];

                    if (!description && !file) {
                        setStatus("Provide at least a description or an image.", "error");
                        return;
                    }

                    let imageBase64 = null;
                    if (file) {
                        try {
                            imageBase64 = await fileToBase64(file);
                        } catch (error) {
                            setStatus("Could not read the selected image.", "error");
                            return;
                        }
                    }

                    const userMessage = createMessage("user", description || "(Image only)", imageBase64);
                    chatLog.appendChild(userMessage.container);
                    scrollChatToBottom();

                    descriptionInput.value = "";
                    imageInput.value = "";
                    previewWrapper.hidden = true;
                    previewImg.src = "";

                    const assistantBubble = createAssistantStreamBubble();
                    chatLog.appendChild(assistantBubble.container);
                    scrollChatToBottom();

                    sendBtn.disabled = true;
                    setStatus("Contacting Ollama...", "info");

                    try {
                        await streamAnalysis(
                            {
                                description,
                                image_base64: imageBase64,
                            },
                            assistantBubble
                        );
                    } catch (error) {
                        assistantBubble.setText(error.message);
                        assistantBubble.markComplete();
                        setStatus(error.message, "error");
                    } finally {
                        sendBtn.disabled = false;
                        scrollChatToBottom();
                    }
                });
            </script>
        </body>
        </html>
        """,
        model=OLLAMA_MODEL,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
