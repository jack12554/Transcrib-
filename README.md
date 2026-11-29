# Whisper speed test (Altare)

faster-whisper (CPU, int8) + ek test page. Page server ke `/` pe hi khulta hai.

## Deploy (Altare)
1. GitHub pe naya repo banao (jaise `whisper-test`), in 4 files upload karo: `main.py`, `test.html`, `requirements.txt`, `.gitignore`.
2. console.altare.gg -> **Create app** -> GitHub repo chuno. Runtime Python detect hoga.
3. Region: Bangkok ya Jakarta (India ke sabse paas).
4. Commands check karo: Start = `python main.py`, Build/install = `pip install -r requirements.txt`.
5. Variables: `WHISPER_API_KEY` = koi lamba random password (zaroori, warna URL jaanne wala koi bhi use kar lega). Optional: `WHISPER_THREADS=2`, `WHISPER_MODEL=large-v3-turbo`.
6. Resources: app ko poora 4 GiB RAM aur 125% CPU do. Health check path: `/health`.
7. Deploy ke baad app ka URL (`...go.altare.global`) browser mein kholo. Key paste karo -> **Server check** -> audio chuno -> **Transcribe**.

Agar page nahi khulta: Altare ke Network section mein app ka allocated port dekho aur variable `PORT` mein wahi number daalo.

## Test order
1. `tiny` (baseline), 2. `small`, 3. `large-v3-turbo`, 4. `large-v3` (sabse last, RAM crash ho sakta hai).
Har baar wahi 30-60 second ka clip use karo. Speed 1x se zyada = audio se tez.
Model pehli baar HuggingFace se download hota hai (time lagta hai, speed mein ginta nahi). Redeploy pe dobara download ho sakta hai.

## API (baad mein PulseCut se jodna ho to)
- `POST /transcribe` (multipart: file, model, language, word_timestamps, vad, beam) -> `{id}`
- `GET /jobs/{id}` -> status, progress, `result.words = [{w,start,end}]` (PulseCut ke format jaisa), `timings`
- `DELETE /jobs/{id}` -> cancel
Header: `x-api-key`.
