---
title: Local face recognition
---
# Local face recognition

[User guide](index.md)

Phase 2 provides detection, embeddings, automatic grouping, a People review interface and persistent
manual corrections. Recognition is optional and disabled initially. It does not identify strangers
through an internet service, assign real names automatically, or transmit images/embeddings.

## Install and choose models

```sh
.venv/bin/pip install -e '.[faces]'
.venv/bin/pidx
```

The optional extra installs InsightFace, ONNX Runtime, NumPy and OpenCV. The base application remains
usable if these cannot be installed. Find faces is disabled when these packages are absent; existing
people and manual corrections remain accessible. Some older InsightFace releases need a compiler and
Python development headers; use a release compatible with your Python version. The implementation
was exercised with InsightFace 2.1 and ONNX Runtime 1.32.0 on Python 3.14.9.

Open **Settings → AI Models → Face settings** and choose a preset:

| Preset | Intended tradeoff | Verified download |
| --- | --- | --- |
| **Buffalo L · Recommended** | Standard starting point; SCRFD-10GF + ResNet50 | About 275 MiB |
| **Buffalo SC · Small** | Compact detector/recognizer for lighter workloads; SCRFD-500MF + MobileFaceNet | About 14 MiB |
| **Antelope v2 · Large** | Larger recognition network; SCRFD-10GF + ResNet100 | About 344 MiB |
| **AdaFace IR-101 · XL** | SCRFD-10G + AdaFace IR-101 trained on WebFace12M, intended for matching across image qualities | About 265 MiB |

The Buffalo and Antelope packs are pinned to the
[InsightFace model-zoo release](https://github.com/deepinsight/insightface/releases/tag/model-zoo).
InsightFace reports stronger recognition results for Buffalo L than Buffalo SC on its model-zoo
benchmarks. Antelope v2 uses a larger recognizer and is absent from that pack comparison.
The AdaFace authors report a 97.66% true accept rate at a 0.01% false accept rate on IJB-C for
AdaFace IR-101 WebFace12M. That measures face verification under their evaluation protocol. pidx
has not benchmarked its accuracy against Antelope v2 on a photo library.
[AdaFace benchmarks](https://github.com/mk-minchul/AdaFace#mixed-quality-scenario-ijbb-ijbc-dataset)

The new preset uses two independently pinned ONNX files from the
[UniFace export](https://huggingface.co/yakhyo/uniface-weights/tree/ec6221554255eb07731c5428e599b7f21dc169ec).
pidx aligns each face with the detector's five landmarks and keeps the encoder's required BGR input.
The [local model comparison](PERFORMANCE.md#local-model-comparison) reports CPU inference timings
for Buffalo L and Antelope v2.

1. Select a preset and review the displayed weight-license terms.
2. Acknowledge that your intended use is permitted, then click **Download & use**.
3. Wait for verification/installation, then click **Save**. Face recognition is enabled by the use action.
4. Face indexing starts automatically after saving, on startup and after successful imports or rescans.

Downloads occur only after the explicit button click. They contact GitHub or Hugging Face
and their release-asset servers for weights. Photos, metadata and face embeddings stay on your device. After
installation, models work offline and the dialog verifies/reuses local files without a network check.
**Cancel download** or closing the dialog cancels setup; cancellation may wait for a current network
read (15-second timeout). Partial downloads are discarded and retried from the start, not resumed.
The previous installation remains in place until its replacement has been downloaded and verified.

Only the detector and recognizer are installed. ZIP traversal/symlinks, duplicate model members,
unexpected sizes and checksum mismatches are rejected; unrelated age/gender models are not installed.
Model files, a license notice and an integrity manifest live under `$XDG_DATA_HOME/focal/models`.
Checksums pin a known release; a changed upstream asset requires a catalog update rather than silently
trusting replacement bytes. Synthetic tests exercise downloads/cancellation/repair without real weights.
Full production-weight downloads have not been exercised in this development session.

**Weight licenses.** The InsightFace packs and the SCRFD detector in the AdaFace preset are
available for non-commercial research. The AdaFace authors make the model available for
non-commercial research and direct users to Michigan State University for commercial licensing.
pidx displays the applicable weight terms before download.
[AdaFace weight terms](https://github.com/mk-minchul/AdaFace#license)

For other licensed models, choose **Custom · Use my own ONNX files**. Select absolute paths to a
five-landmark InsightFace-compatible detector and ArcFace recognizer, record the source/license terms,
acknowledge them and enable recognition. Files must be self-contained ONNX (external tensor files
are unsupported). The custom-file option never downloads anything.

CPU is the default. **Advanced settings** exposes inference device and grouping/detection thresholds.
Explicit local filenames are passed to the inference adapter even for downloaded presets; pidx avoids
`FaceAnalysis()` model-name initialization and its implicit downloads. ONNX Runtime telemetry is
disabled. Loading, inference and grouping run in one background worker and reuse the loaded provider.
Missing/incompatible dependencies/models produce a recoverable error without stopping browsing.
Disabling recognition releases the provider after the operation and retains people/corrections.

Turn on **Small-face detection (slower)** in **Advanced settings** to look for distant faces and
faces in group photos. pidx checks the full image and up to four overlapping regions, merging
repeated detections before recognition. It uses the selected local detector and recognizer. Changing
this setting starts a fresh detection version. pidx archives the previous detections and corrections,
and switching back restores that version as photos are reprocessed.

For NVIDIA acceleration, use a working NVIDIA driver and a GPU build of ONNX Runtime with
matching CUDA and cuDNN libraries. The `faces` extra installs CPU ONNX Runtime by default.
Follow the [ONNX Runtime CUDA compatibility table](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)
to select a build supported by your driver and Python version. Current PyPI builds and older releases
may target different CUDA major versions. In your pidx environment, replace `onnxruntime` with the
compatible `onnxruntime-gpu` build. The `cuda,cudnn` package extras can supply NVIDIA userspace libraries
when offered by the selected build. Both runtime wheels install the same Python module, so keep a
single runtime distribution. The `insightface` package metadata may still request the CPU wheel.
After upgrading face dependencies, check that they have not reinstalled it.

Restart pidx, open **Settings → AI Models → Face settings**, choose **CUDA** and save.
pidx loads locally installed CUDA libraries when the runtime supports it and reports an error if
either face model session starts without the CUDA provider. Choose **CPU** in the same settings to
use CPU inference.

## Minimum faces per person

**Settings → AI Models → Face settings → Minimum faces per person** defaults to **3**. Automatic people groups
with fewer than three current, non-ignored detections are hidden from the normal People list and
person-photo filters. Missing photos, stale detection versions and manually
ignored faces do not count. The limit applies to detections of a person across the library, not the
number of people in one image.

Small groups and their embeddings remain available for matching. A group becomes visible when new
matches reach the minimum; lowering the setting also reveals eligible groups immediately without
running inference again. Set it to **1** to show all automatic groups. Saving applies the change to
existing groups. Old settings without this option receive the default of three.

Named people and groups with a non-ignored, manually confirmed/corrected face are kept visible even
below the minimum. This protects user corrections. Manual ignores remain ignored when the minimum
changes. Enable **Show ignored groups** in **Settings → AI Models** and save to review small groups. Their face thumbnails are
labeled **Below minimum**. Naming, confirming, assigning or explicitly restoring faces can keep a small
group visible. Automatic suppression does not delete detections or modify originals.

## Review and correct people

The People gallery shows one representative crop per group, with the largest groups first.
Within 90 days of the group's latest eligible photo, it prefers an upright, front-facing face and a
portrait-shaped crop, then uses detection confidence, face size and capture date. Pose is estimated
from the detector's five landmarks and can be unavailable or imprecise. Existing crops get pose
estimates on the next compatible **Find faces** pass, without replacing embeddings or corrections.
Ignored faces are only considered in review when a group has no non-ignored crop.
Hover over a card to see its person ID. The gallery
and each group's face matches page through up to 100 items at a time. Double-click a group
or select it and press **Enter** to open its faces in descending photo capture-date order.
Choose **Back to People** to return to the group gallery. To merge two groups, drag one
onto the group you want to keep, then confirm the destination. To look for a possible duplicate,
select a group and choose **Review possible merges…**. pidx compares groups using at least two
distinct photos on each side. It samples across each group's capture dates so photos from a similar
stage can supply the evidence even when older examples look different. The review shows a pair of
crops. **Merge groups** keeps the destination shown in the dialog. **Keep separate** confirms the
two examples and records negative matches so regrouping can respect the decision. After each saved
decision, the same dialog shows the next candidate until there are no more matches. **Cancel** ends
the review and keeps decisions already made. If a preview is unavailable, **Skip** moves on without
saving a decision for that pair.
Groups with overlapping photos, prior negative matches, different saved names, or incompatible models
are excluded from merge review.

For several possible duplicates, select a group and choose **Batch People review…**. Each page shows
up to twelve side-by-side comparisons with capture dates. Choose **Merge** or **Keep separate** on the
rows you want to review, then select **Apply decisions**. The dialog shows which group a merge keeps.
If any chosen merge conflicts with a photo or prior decision, the batch stays open so you can revise
your choices. **Leave for later** preserves the group, and **Skip this batch** advances without saving
the page. **Cancel** discards unapplied choices and keeps batches already saved.

Choose **Refine possible matches…** to recheck up to 24 groups shortlisted by the active model.
The second pass uses Buffalo L, or Antelope v2 if Buffalo L is the active preset. It reopens only
the photos needed for two independent comparisons per group and checks that each face can be matched
unambiguously in its original photo. The first pass and the second pass each use their own model's
embeddings. You can review the second model's suggestions without changing the active preset or
reindexing the library. If weights are missing, pidx asks before downloading the preset.
Accuracy depends on the photos and model. This pass can only check groups found by the shortlist.

Right-click a group for its face matches, photos, and group corrections. Choose **Hide person** to
remove the group from People and person-photo filters. To reverse it, enable **Show ignored groups**
in **Settings → AI Models**, save, then right-click the hidden group and choose **Restore person**.
Hiding keeps the person's name, face assignments and corrections. New matches can continue to be
assigned to the hidden person.

Select one or more face thumbnails to use the correction controls. Double-click a face thumbnail to
open its full photo.

- In the group gallery, right-click a group and choose **Rename…**, or select it and press **F2**. Press **Enter**
  to save or **Escape** to cancel. Renaming confirms the group’s existing detections. Future automatic matches
  remain suggestions until reviewed. If the name matches an existing group regardless of
  capitalization, choose the destination in the inline controls and select **Merge groups**.
  **Cancel** leaves both groups as they were.
- In the photo viewer, hover over a face to see its outline and saved group name. Right-click the face
  and choose **Change person name…**, then use **Save name** to rename the group across the library.
  Matching groups appear in the same inline merge controls.
  The viewer reports when the photo has no face labels available.
- **Confirm** locks selected matches to their current person.
- **Split / reject** moves selected faces to a new anonymous person, locks them, and records a negative
  match against their former person.
- **Assign to…** moves selected faces to an existing person ID and locks the correction.
- **Merge into…** transfers the selected person into an existing target ID and confirms membership.
  If the target has no name, the source's user-provided name is retained. The source identity is kept
  as merged history. You can correct an overly broad merge by selecting faces and splitting them.
- **Ignore** keeps a face detection but excludes it from grouping and photo filters. Enable
  **Include ignored** to see it again, then **Restore** to retain its original confirmed assignment.
- **View photos** opens the paginated photo grid filtered to that identity. The back control returns to People.

**Settings → AI Models → Regroup suggestions** reapplies matching to unlocked memberships using saved
face embeddings. Confirmed, named, split, merged, rejected and ignored corrections are retained.
Anonymous suggestion IDs may change during regrouping. **Face matching strictness** is available
under Advanced settings. Two different detections from the same image cannot automatically join
the same person.

Matching uses up to four varied examples per person and model. Confirmed examples, including ones
obtained through a merge, take priority. A match must meet the cosine threshold and lead the next
eligible person by a clear margin. When two people score too closely, pidx creates a separate
suggested group for review. Compatible matches can receive up to 0.02 each for captures within
seven days and locations within five kilometers. Missing metadata and filesystem timestamp
fallbacks contribute zero.

## Persistence, cancellation and model changes

The database contains people, detections, normalized bounding boxes, assignments/locks, negative
matches and completed photo/model runs. Crop JPEGs and normalized embedding JSON files live under
`$XDG_DATA_HOME/focal/faces` beside the catalog; the directory is private to your user. pidx data directories use mode 0700 and the catalog uses mode 0600. These files are
sensitive biometric data, not disposable thumbnails. Include them with the catalog in protected backups.
Original photos remain untouched.

Each model space is fingerprinted from both ONNX files, the InsightFace version, detection threshold
and pidx preprocessing version. Incompatible spaces are never compared. Unchanged images, including
images without faces, reuse completed results. Missing/corrupt assets are regenerated while preserving
existing correction rows. Failed images are not marked complete and retry on the next **Find faces** run.

Changed photo checksums or model fingerprints create new detection versions. Old face rows and their
corrections remain archived; they are not blindly transferred to new boxes/model spaces. The currently
indexed model/checksum is shown. Switching back to the original model and checksum recovers those
assignments. Rescan folders before running faces after modifying original files.

Cancellation stops between photos/candidates; one ongoing model load or inference must finish first.
Completed per-photo transactions survive cancellation or restart. Interrupted local indexing jobs
resume while a compatible model is enabled and indexing is active. Use **File → Pause AI indexing**
to pause both face and object indexing after the current inference. Your pause setting survives
restart. **File → Resume AI indexing** continues from completed work. Use **Settings → AI Models → Find faces**
or **Settings → Jobs** to retry a failed or explicitly cancelled job. Use **Cancel face indexing** in **Settings → AI Models** to stop a running face job.
Model downloads never automatically resume. See
[the library guide](LIBRARY.md) for monitoring, catalog Trash and protected backups.
Normal errors/cancellation clean uncommitted assets; a forced process kill can leave unreferenced files.
There is no automatic biometric-data purge. Model downloads require the explicit setup action described above.

## Verification and limitations

Tests use synthetic images and injected inference providers. An optional integration test generates
small constant-output ONNX models and runs the actual InsightFace/ONNX adapter with Python socket
connections blocked. It requires installed optional dependencies, but never downloads weights. This
verifies the adapter with synthetic data. CUDA was additionally checked on an RTX 2060 with
synthetic ONNX operations and face sessions. Pretrained-model accuracy and physical Wayland/X11
operation need separate validation.

Grouping processes unassigned faces in catalog ID order. It samples candidate examples across each
group's timeline and caches a bounded set of examples while the catalog is stable. NumPy scores
examples in bounded batches with exact checks near the threshold. The pure-Python fallback uses
the same matching rules. Comparisons scale with the number of unassigned faces and candidate
examples. Photos are reduced to at most 2400 pixels on the longest side before detection; small/distant/occluded faces
can be missed, and similar-looking people can be grouped incorrectly. Always review automatic matches.
