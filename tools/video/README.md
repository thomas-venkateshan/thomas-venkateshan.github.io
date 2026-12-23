# Intro video

These scripts make the "About Me" video from `script.json`. Everything runs on your own computer. The voice is computer-generated.

You need Node 22, Microsoft Edge, FFmpeg, and a folder `VOICE` outside git with the npm package `kokoro-js` and the Kokoro-82M model in `VOICE/model`.

    node tools/video/voice.mjs VOICE WORK FFMPEG
    node tools/video/render.mjs WORK FFMPEG

`WORK` is a folder outside git for intermediate files. The first command takes about a minute, the second about four.

| File | Does |
|---|---|
| `script.json` | the words, the voice, its speed, and how names are pronounced; a <code>&#124;</code> starts a new caption |
| `voice.mjs` | reads the words aloud and writes `assets/intro.mp3`, `assets/intro.vtt`, and the time of every word and sound |
| `stage.html` | the picture: slides, avatar, lips and captions at any moment |
| `render.mjs` | films the stage and writes `assets/intro.mp4` and `assets/intro.webp` |

To look at single moments without making the whole video, add seconds: `node tools/video/render.mjs WORK FFMPEG 3.2 14.5`.

Slides wait for certain words, for example "Django". If you change such a word in `script.json`, change it in `stage.html` too; the scripts stop and name the word they miss. The page also shows the words as text ("Read it instead" in `index.html`), so update that copy as well.
