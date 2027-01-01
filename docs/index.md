---
title: pidx User Guide
---

pidx is a private photo and video library for Linux. Add your existing folders, browse
by date or place, organize media into albums, and review duplicates. Your original
files stay where they are, untouched.

- [Install and open pidx](#install-and-open-pidx)
- [Add and browse photos](#add-and-browse-photos)
- [Play videos](#play-videos)
- [Find document images](#find-document-images)
- [Albums, Places, duplicates, and backups](LIBRARY.md)
- [Search and suggested tags](SEARCH.md)
- [Face recognition and People](FACES.md)

![The pidx library in the optional sidebar layout, with a grid of sample photos.](screenshots/library.png)

## Install and open pidx

Install Git, Python 3.12 or newer, and Python's venv support. On Debian or Ubuntu
you may also need the Qt runtime packages
`libegl1 libgl1 libxkbcommon-x11-0 libxcb-cursor0`. ExifTool is optional and
provides richer metadata.

```sh
git clone https://github.com/charanpald/img.git
cd img
python3 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/pidx
```

To add pidx to your desktop application menu, run
`.venv/bin/pidx --install-desktop`. From this checkout, install the optional
HEIF codec with `.venv/bin/python -m pip install '.[heif]'`. JPEG, PNG, WebP
and TIFF are supported. RAW decoding is unavailable.

## Add and browse photos

Use the **Library section** dropdown above the gallery to switch between views. **View → Show
sidebar** or **F9** switches between the compact dropdown and the full list. pidx remembers the layout.

1. Choose **File → Add folder…** or drop a directory into the window. Photos appear as
   pidx indexes them in the background.
2. Double-click a photo or press **Enter** to open it in the main window. Use the arrow
   keys to move between photos, the mouse wheel to zoom, and dragging to pan.
   **F11** toggles full screen. **Escape** exits full screen or returns to thumbnails.
   The **Back** button returns to the gallery. Rotation affects the view.
3. Right-click selected photos in the grid to toggle favorites, add them
   to albums, or move them to catalog Trash. Restore them from **Trash**.

Use **File → Rescan folders** to check for added, changed, or missing files. If you
cancel indexing, completed entries remain available.

## Play videos

Use **Settings → AI Models → Whisper setup** in the Video transcription row to install private copies of
FFmpeg and ffprobe, or make your distribution's `ffmpeg` and `ffprobe` available on `PATH`.
Add or rescan folders to index MP4, MOV, M4V, MKV, WebM, AVI, and MPEG clips.
Videos appear in the library and in **Videos**, with a play badge on their thumbnails.
Click a video thumbnail to open it and start playback. Ctrl-click or Shift-click selects videos for
group actions. Use the **Play/Pause** and **Mute/Unmute** icons or the seek bar in the player.
The **Volume** slider next to mute remembers your level for future videos.
Playback depends on the codecs available to Qt Multimedia. Video sound uses the system's default
audio output and follows changes to that device. Face and semantic indexing process still images.

### Search spoken words

Open **Whisper setup** in the Video transcription row under **Settings → AI Models**, or in a
transcript dialog. Choose **Whisper Base** for lower CPU and memory use or
[**Whisper Large v3 · XL**](https://huggingface.co/ggerganov/whisper.cpp/blob/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-large-v3.bin)
for a larger multilingual model. A fresh install on desktop Linux x86-64 or ARM64 fetches the
selected weights, whisper-cli, FFmpeg, and ffprobe. pidx verifies sizes and checksums before
activation. A fresh install takes about 192–205 MiB for Base or 3 GiB for Large v3. Switching
presets reuses installed tools and previously verified weights. Files and MIT/LGPL notices stay
in pidx's private data directory.
The [offline Flatpak package](../packaging/README.md#flatpak-recipe--not-yet-runtime-validated)
requires network access to be granted for downloads.

Right-click a clip in **Videos** or in the player, choose **Transcript…**, then choose
**Transcribe with Whisper**. Transcription uses the active preset from Whisper setup.
The transcript shows timestamps and includes **Copy transcript** for the full text.
**Videos → Search transcripts…** searches across
saved transcripts. Select a line and choose **Open at timestamp** to hear it in the original clip.
Search matches literal text within each line, ignoring case. Automatic transcripts can contain errors.

Transcription uses the first audio track. Audio extraction and recognition run locally after you
request them. Temporary audio is removed when the job finishes or cancels. Saved transcripts are
included in the private catalog backup and tied to the video's indexed checksum.

## Find document images

**Documents** collects image files such as photographed receipts, forms, and scanned
pages. Right-click gallery images and choose **Mark as document** or **Exclude from
Documents** to make a decision that survives reindexing. With the optional local
semantic model enabled in **Search → Search & tag settings**, semantic indexing also
looks for likely documents and reuses existing image embeddings where possible.
Automatic results are estimates.

## Find photos

Open **Search** to filter by dates, tags, favorites, camera, album, and other
catalog metadata. Metadata filtering works without a model. You can optionally
enable [semantic search](SEARCH.md) for queries such as “a dog running on the
beach” and [face recognition](FACES.md) to group photos in **People**. Both run
locally. Review the model license before starting an optional model download.

## Protect your library

Keep a separate backup of your original photos. A pidx catalog backup saves
organization and settings stored in the catalog, along with referenced AI
assets. Backups can contain sensitive metadata and face data and are stored
without encryption. Follow the [backup and restore guide](LIBRARY.md#backup-and-restore)
when moving a catalog to another machine or recovering it.

[View the source on GitHub](https://github.com/charanpald/img)
