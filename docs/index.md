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

## Caption images

Right-click a still photo and choose **Caption…** to write or edit its description. For English
drafts, install the optional runtime with `.venv/bin/pip install -e '.[caption]'` in a source checkout,
or install `pidx-photos[caption]` in a Python installation. Then open **Settings → AI Models →
Caption model setup** to review the model terms and download BLIP Base, about 945 MiB. Caption
generation runs on the CPU and keeps photos on the device.
[BLIP Base model card](https://huggingface.co/Salesforce/blip-image-captioning-base)

Choose **Generate draft** in the caption editor. Review the description before saving it. An
unchanged draft is labeled AI-generated, and revised wording is labeled as an edited AI caption.
Clear the text and save to remove a caption. Saved text lives in the catalog and is included in
catalog backups. The BLIP installation can be downloaded separately on a fresh installation.

In **Search → Structured filters → Caption contains**, enter words from a saved description.
This matches literal text and works with the concept box empty. Generated drafts become searchable
after you save them. Unedited AI captions for old versions of a photo are excluded after a rescan.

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

### Search text in documents and screenshots

Install Tesseract and its English language data in the environment where pidx runs. On Debian
and Ubuntu, the packages are `tesseract-ocr` and `tesseract-ocr-eng`. pidx looks for Tesseract on
`PATH` first. If pidx is launched from a Flatpak development environment that already has host
command access, it can also use the host's `/usr/bin/tesseract`. For a Flatpak without host
command access, use Tesseract in that runtime or launch pidx from your system terminal.
[Tesseract installation guide](https://tesseract-ocr.github.io/tessdoc/Installation.html)

Open **Documents → Recognize text… → Index text** to recognize words in document images and
screenshots. The batch includes common names such as `Screenshot`, `Screen Shot`, and `Spectacle`,
and images in `Screenshots` or `Screen Captures` folders. For another image, right-click it and
choose **Recognized text… → Recognize text**. The same dialog lets you read or copy its result.

Choose **Search recognized text…** from the OCR dialog or open
**Search → Structured filters → Recognized text contains**. Enter a phrase or identifier such as
`INV-402`. The filter ignores case and line breaks between words. Text stays in the local catalog
and is included in backups. Rerunning the batch skips current results and picks up changed images
after rescanning their folders.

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
