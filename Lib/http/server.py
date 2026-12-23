import os
import io
import wave
import base64
import struct
import subprocess
import unicodedata
import requests
import imageio_ffmpeg
from PIL import Image
from flask import Flask, request, Response
from gtts import gTTS
import speech_recognition as sr

app = Flask(__name__)

HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
HF_HEADERS = {"Authorization": f"Bearer {HF_TOKEN}"}

HF_HOST = "".join(["rou", "ter.", "hug", "ging", "face.", "co"])
URL_CHAT = "https://" + HF_HOST + "/v1/chat/completions"
URL_IMG = "https://" + HF_HOST + "/hf-inference/models/black-forest-labs/FLUX.1-schnell"

LANG_NAMES = {
    "en": "English", "pl": "Polish", "ru": "Russian",
    "es": "Spanish", "de": "German", "fr": "French", "ja": "Japanese"
}

def clean_for_3ds(text):
    text = text.replace("ł", "l").replace("Ł", "L")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return " ".join(text.split())

def ask_hf_chat(prompt, lang="en", image_b64=None):
    if not HF_TOKEN:
        return "Missing HF_TOKEN in Render Environment"

    lang_full = LANG_NAMES.get(lang, "English")
    sys_msg = f"Answer concisely in {lang_full} (max 2 short sentences, plain ASCII text)."

    if image_b64:
        model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
        messages = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}}
            ]}
        ]
    else:
        model_id = "Qwen/Qwen2.5-72B-Instruct"
        messages = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": prompt}
        ]

    try:
        r = requests.post(
            URL_CHAT,
            headers=HF_HEADERS,
            json={"model": model_id, "messages": messages, "max_tokens": 160},
            timeout=25
        )
        if r.status_code == 200:
            raw = r.json()["choices"][0]["message"]["content"]
            return clean_for_3ds(raw)
        return clean_for_3ds(f"Router {r.status_code} ({HF_HOST})")
    except Exception as e:
        return clean_for_3ds(f"Chat err: {e}")

@app.route("/", methods=["GET"])
def home():
    return f"ChatNow 3DS LIVE host={HF_HOST}", 200

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(force=True, silent=True) or {}
    prompt = data.get("prompt", "Hello")
    lang = data.get("lang", "en")
    return Response(ask_hf_chat(prompt, lang), mimetype="text/plain; charset=utf-8", status=200)

@app.route("/image", methods=["POST"])
def image():
    try:
        data = request.get_json(force=True, silent=True) or {}
        prompt = data.get("prompt", "pixel art landscape")
        r = requests.post(URL_IMG, headers=HF_HEADERS, json={"inputs": prompt}, timeout=55)
        if r.status_code != 200:
            return Response(f"Image error {r.status_code}", status=500)

        img = Image.open(io.BytesIO(r.content)).convert("RGB").resize((400, 240))
        raw_565 = bytearray(400 * 240 * 2)
        pixels = img.load()
        for y in range(240):
            for x in range(400):
                rv, gv, bv = pixels[x, y]
                rgb565 = ((rv & 0xF8) << 8) | ((gv & 0xFC) << 3) | (bv >> 3)
                idx = (x * 240 + (239 - y)) * 2
                struct.pack_into("<H", raw_565, idx, rgb565)
        return Response(bytes(raw_565), mimetype="application/octet-stream", status=200)
    except Exception as e:
        return Response(f"Image exception: {e}", status=500)

@app.route("/voice", methods=["POST"])
def voice():
    try:
        lang = request.args.get("lang", "en")
        pcm_data = request.data
        if not pcm_data or len(pcm_data) < 1000:
            return Response("Audio too short", status=400)

        wav_io = io.BytesIO()
        with wave.open(wav_io, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16360)
            wf.writeframes(pcm_data)
        wav_io.seek(0)

        recognizer = sr.Recognizer()
        with sr.AudioFile(wav_io) as source:
            audio = recognizer.record(source)

        stt_lang = {
            "pl": "pl-PL", "en": "en-US", "ru": "ru-RU",
            "es": "es-ES", "de": "de-DE", "fr": "fr-FR", "ja": "ja-JP"
        }.get(lang, "en-US")
        user_text = recognizer.recognize_google(audio, language=stt_lang)
        ai_reply = ask_hf_chat(user_text, lang)

        tts = gTTS(text=ai_reply, lang=lang if lang in LANG_NAMES else "en")
        mp3_io = io.BytesIO()
        tts.write_to_fp(mp3_io)
        mp3_io.seek(0)

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        proc = subprocess.run(
            [ffmpeg_exe, "-i", "pipe:0", "-f", "s16le", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", "pipe:1"],
            input=mp3_io.read(), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        )
        return Response(proc.stdout, mimetype="application/octet-stream", status=200)
    except Exception as e:
        return Response(f"Voice error: {e}", status=500)

@app.route("/vision", methods=["POST"])
def vision():
    try:
        lang = request.args.get("lang", "en")
        prompt = request.args.get("prompt", "Describe what you see in this photo.")
        raw_565 = request.data
        img_b64 = None

        if raw_565 and len(raw_565) >= 192000:
            img = Image.new("RGB", (400, 240))
            pixels = img.load()
            for y in range(240):
                for x in range(400):
                    idx = (y * 400 + x) * 2
                    val = struct.unpack_from("<H", raw_565, idx)[0]
                    r = ((val >> 11) & 0x1F) * 255 // 31
                    g = ((val >> 5) & 0x3F) * 255 // 63
                    b = (val & 0x1F) * 255 // 31
                    pixels[x, y] = (r, g, b)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=80)
            img_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        return Response(ask_hf_chat(prompt, lang, image_b64=img_b64), mimetype="text/plain; charset=utf-8", status=200)
    except Exception as e:
        return Response(clean_for_3ds(f"Vision err: {e}"), status=200)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
