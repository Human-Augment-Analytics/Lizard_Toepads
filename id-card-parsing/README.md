# ID Card Parsing

Use the [end-to-end pipeline](#end-to-end-ocr-pipeline) to locate and read a
collection tag in a full scan. Use the desktop annotator to label card positions
or the template builder to define fields. The reader can run without either GUI.

## Setup

From the repository root, use Bash, [uv](https://docs.astral.sh/uv/) and unzip.
The training project and reader use different NumPy and OpenCV versions.
Keep the reader in its own environment.

```bash
cd id-card-parsing
bash setup-reader.sh
source .venv/bin/activate
```

The script creates a Python 3.11 environment here, installs the CPU reader
including Ultralytics, extracts `best.pt` from the bundled ZIP and loads the
detector. It keeps the OpenCV contrib wheel required by PaddleX. The first
OCR run needs internet access to download the English recognition model.
For a test without lab scans, follow the
[LizardMorph demo](https://github.com/Human-Augment-Analytics/LizardMorph/blob/main/docs/card-ocr.md).

For the unit tests, run `uv pip install --python .venv/bin/python pytest` and
`.venv/bin/python -m pytest -q tests`. Tk tests require Tkinter and a display.
If a uv-managed Python cannot locate `init.tcl`, check for the Tcl and Tk
directories under its base prefix. For the Python 3.11 build with Tk 8.6, use

```bash
base=$(python -c 'import sys; print(sys.base_prefix)')
export TCL_LIBRARY="$base/lib/tcl8.6" TK_LIBRARY="$base/lib/tk8.6"
```

### Desktop annotation

The desktop annotator requires Tkinter. It supports manual oriented bounding
boxes (OBBs), automatic template detection and JSON annotations.

Prepare the inputs:

- Put source images in `data/` as `{id}.jpg`, for example `0001.jpg`.
- Use the supplied `template/template.jpg` for the Spring 2026 form.
- Start with a few scans rather than copying the entire dataset; source images
  can be very large.

Launch from `id-card-parsing/`:

```bash
python -m annotator
```

The main window shows centered **Loading…** with an animated bar while libraries
and images load in the background. Template features are prepared when an image
first needs detection. Image changes use the same centered loading indicator;
saved annotations can load without template preparation.

## Annotation

Search for an image number and click **Search** or press **Enter**. `68`, `0068`,
and `0068.jpg` all select `0068`. Search errors appear below the field. The header
shows the current image ID and its position in the available image list. This
count is the number of available files, not the highest numeric ID.

Use Prev/Next or the image-list scrollbar to navigate. The sidebar also scrolls
so its controls remain reachable in short windows.

### Mouse and view controls

- **Left-click and drag:** draw a new box.
- **Drag a corner handle:** resize the box while keeping the opposite corner fixed.
- **Angle slider:** rotate the box; the displayed value is in degrees.
- **Middle-click and drag:** pan the image.
- **Mouse wheel:** zoom around the cursor.
- **Canvas scrollbars:** move horizontally or vertically through a zoomed image.
- **Fit image:** center the complete preview in the viewport.

Images initially fit the viewport. Zooming, panning, scrolling, and fitting
change only the view, not the stored annotation coordinates. Box editing, angle
adjustment, and saving are disabled while another image loads.

### Template detection and review

The matcher uses printed card features to predict the card boundary, then refines
nearby edges where contrast is clear. It prefers nearby card edges over stronger
background objects and avoids unrelated black padding boundaries. Weak edges
retain their estimate; automatic boxes are constrained to the visible scan area
while preserving rotation.

Existing annotations take precedence over automatic detections. If the template
is unavailable or no reliable match is found, draw the box manually. Unreadable
saved annotations are reported without preventing manual repair; clicking Save
explicitly replaces the damaged annotation.

Review every automatic box before accepting it. Rounded corners can leave small
background areas inside a rectangular box. Clipped cards, unusual layouts, and
low contrast may need manual adjustment.

### Save and reset

- **Save annotation** saves only the currently displayed image, including edits.
- **Reset box** restores the box and angle initially loaded for that image: its
  template detection or saved annotation. If no initial box existed, Reset clears
  a manually drawn box. Reset does not change the file until you click Save.

Unsaved edits survive image switches during the session. Closing warns before
those edits are discarded; they are not recovered after restarting the app.
Failed image loads retain the previous image, and failed saves retain your edits
and any previous JSON. Completed files are published atomically so a failed write
does not expose a partially written annotation.

## Bulk save

**Save range…** opens a separate dialog for inclusive numeric start/end IDs, such
as `0001` through `0100`. Each available image uses its own template detection.
The current editor box and manual edits are not copied to other images; save
manual edits first if you want to keep them on disk.

Bulk saving skips:

- Existing annotation files, including files created by another writer.
- Missing image IDs.
- Images without a reliable detection.

Per-image processing or write failures are reported, and remaining images are
still attempted. The dialog shows measured progress and saved/skipped/failed
counts. After completion, the progress bar resets and a scrollable results list
shows IDs and reasons. Contiguous missing IDs appear as inclusive ranges.

**Cancel** stops further work when cancellation is observed and keeps files
already saved. Closing the app also cancels the batch. A write already committed
remains saved; the results list identifies images left unprocessed by cancellation.
Review bulk-generated boxes before using them for training.

## Files and coordinate format

- `data/{id}.jpg`: source scans, excluded from Git by the repository's ignore rules.
- `template/template.jpg`: cropped reference card used for matching.
- `annotations/{id}.json`: annotation records containing metadata and geometry,
  without image pixels.

The default preview is **1024 × 1024 pixels**, with the source image resized and
letterboxed. Each JSON record stores:

- The image ID and target resolution.
- Forward and inverse affine transforms between original and preview coordinates.
- The oriented box as `[cx, cy, width, height, angle]` in preview pixels, with the
  angle in **radians**.
- Four box corners in box-relative **TL, TR, BR, BL** order, defined in the box's
  unrotated frame.

Use the inverse transform to reconstruct geometry in original-image coordinates.
These JSON records are the annotator's own format, not YOLO label files. A
separate conversion step is needed to produce the training labels and normalized
coordinates required by your chosen model.

## PaddleOCR handwriting extraction

`card_ocr` extracts writing from template-aligned card fields using the English
PP-OCRv5 recognizer (`en_PP-OCRv5_mobile_rec`) on CPU. The annotator stays
independent of the OCR framework. The pipeline manages its generated output
under `results/ocr/current/`. The notebook and CLI use only PaddleOCR.

### Reader environment

Use the [isolated environment](#setup) for all commands in this guide. Select
`id-card-parsing/.venv/bin/python` as the interpreter for notebooks.

### Use the notebook

Open `notebooks/paddle_ocr.ipynb` with the reader environment selected as the
kernel (for example, `omscs`). OCR uses that kernel’s Python. Restart the kernel
after code updates.

For the first run, set `RUN_MODE='run'` and choose **Run All**. To inspect saved
results without inference, use `RUN_MODE='review'` (the notebook default). If
you change the image IDs, fields, or preprocessing settings, use run mode with
`START_NEW_RUN=True` to rebuild the current output.

- `RUN_MODE='review'` opens saved Paddle predictions, displays crops and generated
  text. It does not run OCR or install packages.
- `RUN_MODE='run'` prepares missing crops and runs Paddle once in a separate CPU
  process. Successful recognition replaces the saved JSON/CSV pair in
  `results/ocr/current/predictions/paddle/`. Interrupting the cell stops recognition.

The default cards are `0010`, `0011`, `0014`, `0015`, and `0043`, with 14 standard
fields each. Update `IMAGE_IDS` or `FIELDS` to select other inputs. Optional
corrected-date, header-note, other-species and bottom-note regions remain in
`template/fields.json` for cards that need them.

`START_NEW_RUN=False` reuses crops only when IDs, fields and preprocessing recipe
match. Set it to `True` in run mode to rebuild `results/ocr/current/`. A failed
crop rebuild preserves the existing run. A successful rebuild replaces the run
and removes predictions for the previous crops. Review mode only reads matching
saved crops and predictions. The pipeline creates all output directories itself.

Run [setup](#setup) before opening the notebook. The notebook uses its selected
kernel and leaves the environment unchanged.

### Compare crops and OCR text

Run **Review predictions** to inspect each input crop beside
its raw Paddle text and extracted value. `SHOW_IMAGE_IDS` limits the displayed cards;
`SHOW_RAW_CROPS=True` also displays aligned raw crops.

Missing predictions and recognition errors are distinct from genuinely empty
model outputs. There are no human-label or crop-review output lines.

### Prepare crops with the CLI

```bash
python -m card_ocr prepare --ids 0010 0011 \
  --fields time mass perch initials flag
```

With no IDs, preparation selects the first three available scans. Numeric IDs
accept omitted leading zeros. Large JPEGs use draft decoding followed by a card
warp at a default width of 1,000 pixels. Saved outer-card annotations are read
first; template matching is the fallback. Internal SIFT/RANSAC registration
rejects unreliable fits before extracting writing regions.

Field boxes and margins are normalized to the upright template. Margins sample
source pixels before cropping. Cleanup removes known printing while protecting
added handwriting. Header cleanup conservatively removes separate printed ID
fragments without shrinking genuine notes; ambiguous connected strokes stay
intact. Keep raw crops for inspecting overlaps and unusual writing.

Output includes:

- `manifest.json`: crop coordinates, original-scan polygons, preprocessing recipe,
  registration diagnostics and crop warnings.
- `{id}/card.png`, `card_clean.png`, `fields.png`, and `scan_fields.jpg`: aligned
  card images and coordinate overlays.
- `{id}/{field}.png` and `{field}_raw.png`: exact cleaned OCR inputs and raw crops.
- Checkbox images and measurements in `manifest.json`: heuristic checkbox
  suggestions, separate from text recognition.

The default output is `results/ocr/current/`. Use `--replace` to rebuild an
existing run. The entire previous run directory is replaced. Keep only
generated files there and use a separate directory for inputs. Crops are prepared in a temporary directory and published only
after every selected image succeeds. Source scans and annotations remain intact.

### Run Paddle with the CLI

```bash
python -m card_ocr run --manifest results/ocr/current/manifest.json
```

Paddle runs on CPU. `--model-id` overrides the checkpoint. Predictions default to
`predictions/paddle/results.json` and `results.csv` inside the run. Use `--replace`
to rerun; failed recognition preserves the previous pair. The notebook uses this
replacement behavior automatically. `--output` selects an alternative JSON filename. Its CSV companion uses the same stem.

The model cache defaults to `.cache/card-ocr` inside the active environment and
can be changed with `--cache-dir`. First use may download checkpoint files.

The JSON retains unchanged OCR text in `predictions` and extracted card records
in `data`, along with the exact extraction rules used. CSV contains one row per
card with the extracted values. Crop warnings remain in the manifest.

### Configure extracted values

`template/ocr_rules.json` defines each field's `type` and extraction `pattern`.
Integer and decimal fields can specify `min`/`max`; text fields can specify
`case`. Time fields define accepted `input_formats` and their output `format`:
`9.45` becomes `09:45`, and `1333` becomes `13:33`. Decimal measurements
such as mass `2.37` stay decimal. Dotted initials such as `x . y.` become
`X.Y.`. Day, month, and year are one- or two-digit integers.
Their patterns accept a stray dot between digits and `remove_characters: "."`
removes it: `1.3` becomes day `13`, `0.5` becomes month `5`, and `2.6` becomes
year `26`. Four-digit years are not accepted by the default rules. Decimal
measurement fields retain their decimal points.

The `date` definition combines those components into `DD/MM/YY`. Its explicit
`century: 2000` is used only for calendar checks such as leap days; the extracted
year remains `26`, and the combined date is `13/05/26`.

A pattern must find exactly one value. Empty, ambiguous, out-of-range, or invalid
values become JSON `null` and empty CSV cells. Rules do not substitute guessed
characters or establish that a plausible OCR value is correct. When nonblank
numeric or time OCR cannot be parsed, the pipeline retries the aligned raw crop
once, followed by a binary ink mask if needed. JSON retains `retry_text`,
`retry_crop`, and `retry_processing` when masking recovered a usable reading.
Numeric `retry_decimal_aliases` can interpret a middle dash as a decimal point
when a changed retry preserves or recovers digits: `30-1` becomes `30.1`.
An unchanged ambiguous reading such as `3-1` stays empty. Extraction uses a retry
only if the primary value cannot be parsed. The notebook shows both readings.
No missing digits are inserted by the rules. Fields without
a rule retain trimmed text. Recognition failures remain separate from parsing.

CLI recognition accepts `--rules path/to/ocr_rules.json`; the notebook uses
`RULES_PATH`. Review applies the current rules to saved raw text without running
Paddle or rewriting saved predictions. The next successful OCR run saves the
new structured JSON and CSV. Rule changes do not require rebuilding crops.

Cold imports and native-library startup can take longer than subsequent runs.

## Field template builder

`template_builder` turns one blank card image into a reusable **field template**:
a single JSON describing where every field lives on a normalized card and what
kind of value each holds. A later pipeline consumes this template to auto-crop
fields and route each crop to PaddleOCR with a per-field dictionary.

Launch from the `id-card-parsing/` directory (Tkinter must be available, same as
the annotator):

```bash
python -m template_builder
```

Workflow:

1. **Open image** and drag to draw an oriented box around the card; the angle
   slider rotates it. This hand-crops the card out of its background.
2. **Normalize** rectifies the card upright and resize-pads it onto a square
   canvas (default 512x512, configurable on the fields screen). Padding uses a
   solid fill (white by default) so non-square cards keep their aspect ratio.
3. On the normalized card, use the **Tool** control to switch between two modes:
   - **Draw** (default): each click-and-drag spawns a new field box. Existing
     boxes are never affected, so drawing a second box keeps the first. After a
     box is drawn the tool drops into Select so you can label it right away.
   - **Select**: click a box to select it, drag its interior to move it, drag a
     corner handle to resize it, and press **Delete** (or the Delete field
     button) to remove the selected box.

   For each box set its **name** and **crop type** in the side panel:
   - **Field (OCR)** (default): text is recognized, so set a **datatype**
     (`text`, `integer`, `number`, `time`) and an optional recognition
     **dictionary**. Rendered in blue.
   - **Checkbox**: a non-OCR crop (checkbox / pixel-intensity readout). Datatype
     and dictionary are disabled since they do not apply. Rendered in green with
     a checkbox marker. The metadata applies to the currently selected box.

   Re-opening a card that already has a saved template auto-restores its card
   crop and all field boxes after you press Normalize, so you can edit an
   existing template rather than redraw it. Templates saved before crop types
   existed load with every box treated as a `field`.
4. **Save template** writes `template/field_template.json` (configurable). Saving
   is blocked until every box has a unique, valid name (`[a-z][a-z0-9_]*`).

The field `box` uses the same `[left, top, right, bottom]` fraction convention as
`card_ocr`'s layout, and the datatypes match the extraction engine, so
`template_builder.export_layout.to_fields_layout` emits a `fields.json` that
`card_ocr.fields.load_layout` accepts directly. Checkbox crops are routed
separately: `to_checkboxes_layout` emits a `checkboxes` section accepted by
`card_ocr.fields.load_checkboxes`, and both `to_fields_layout` and `to_ocr_rules`
exclude checkbox boxes. The names `scan_id`, `image_id` and `status` are reserved.
Avoid `date` when the rules derive it from individual fields.
The per-field `dictionary` is stored verbatim for the OCR
stage to resolve; this tool does not load or validate dictionary contents.

The backend (`config`, `normalize`, `template_record`, `export_layout`,
`backend`) has no Tkinter dependency and is unit tested headlessly under
`tests/` (`test_config`, `test_normalize`, `test_template_record`,
`test_export_layout`, `test_template_backend`, `test_template_ui_smoke`).

## End-to-end OCR pipeline

`card_pipeline` reads scans with a field template from `template_builder`:

1. **Detect:** a trained YOLO-OBB model finds the card on a letterboxed preview
   (`--detect-size`, default 1280, matching the model's training size).
2. **Canonicalize:** corners are reordered to TL, TR, BR, BL using the template
   card's aspect ratio, so a portrait card stays portrait.
3. **Normalize:** the card is rectified from a bounded high-resolution decode
   and resize-padded to a square canvas.
4. **Align:** the card is registered to the blank `template/template.jpg` (SIFT
   + homography). This corrects cards scanned upside down and tightens the fit
   beyond the detector box. Cards that cannot be registered are reported as
   `alignment_failed` instead of producing misplaced crops.
5. **Crop and read:** each `field` box is cropped and read with PaddleOCR, then
   filtered by its dictionary. Checkbox crops are compared with the aligned
   blank card. The comparison ignores printed brackets and looks for connected
   strokes that are darker than or differ in color from the surrounding paper.

After [setup](#setup), put full scans under `id-card-parsing/data/`. Give
each scan a unique filename stem using letters, digits, underscores or hyphens.
Run the same CPU settings as LizardMorph from `id-card-parsing/`.

```bash
python -m card_pipeline run --weights models/yolo11m_obb/best.pt \
  --canvas-size 1024 --rules template/ocr_rules.json --device cpu --ocr-device cpu
```

Without the explicit CPU flags, the detector tries CUDA, Apple MPS and CPU according to
PyTorch availability. PaddleOCR independently uses a CUDA GPU when its Paddle
runtime supports one, otherwise CPU. The command prints both selected devices.
On macOS, PaddleOCR uses CPU. Use `--device cpu` or `--ocr-device cpu` to force
CPU for either component; `--device cuda` / `--device mps` and
`--ocr-device gpu` require the corresponding runtime to be available.

Use `--n 10` to process up to the first 10 scans in sorted ID order, or
`--ids 2 3` to choose specific scans (numeric IDs accept omitted leading zeros).
Other options include
`--confidence 0.25`, `--rules template/ocr_rules.json` for typed values,
`--output results/pipeline/run1`. Rerunning into an existing pipeline output
directory automatically replaces its predictions and scan crops after the new
run has been saved; a setup failure leaves the previous run intact. Template
boxes are fractions, so `--canvas-size` can exceed the
template's canvas to give handwriting more pixels; 1024 is a good default.

Dictionaries: a field's `dictionary` is `numeric`, `alphanumeric`, `alpha`,
`all`, or a literal allow-list such as `0123456789.`. Empty or `all` means no
filter. Each field keeps the unfiltered `raw_text` beside the filtered `text`.

Outputs in the run directory: `predictions.json` (per-scan detection,
alignment, and per-field results with statuses), `predictions.csv` (one row
per scan, one column per field), and `scans/<id>/` with `card.png`,
`overlay.png`, `card_unaligned.png`, and `crops/<field>.png`. One failing scan
or field never stops the run; the command exits with status 1 if any failed.

For checkboxes, JSON reports `checked: true` for a mark, `false` for an empty
box, and `null` for uncertain readings. The CSV uses `true`, `false`, and
`uncertain`. When using `--no-align`, checkbox results are `deferred` in JSON
and blank in CSV because the comparison requires an aligned form.

Checkbox detection covers the full saved template rectangle in the aligned card.
The saved checkbox crops and overlays show this complete detection area. The
`card_ocr` preparation path also uses each checkbox's saved `box` from
`fields.json` as its detection boundary.

If a dependency is missing, run `bash setup-reader.sh` from `id-card-parsing/`
and check that `python` points to the reader's virtual environment.

### Evaluate extracted fields

Keep one `results/verified_labels.json` file with values you verified against
the original scans. Add each reviewed card under its exact scan ID and use the
field names from the run. These values are examples:

```json
{
  "0001": {"day": "12", "cb_f": true, "cb_m": false, "time": null}
}
```

Use strings for OCR text, including `""` for a confirmed blank. Use JSON
booleans for checkboxes. Omit unreviewed fields or set them to `null` to skip
them. With `--rules`, a numeric output can match an equivalent string label
such as `"12"`. An explicit `null` output from the rules matches a confirmed
blank when the field was processed successfully.

```bash
python -m card_pipeline evaluate \
  --predictions results/pipeline/current/predictions.json > results/evaluation.json
```

Use `--labels PATH` to read a different labels file.

The report gives match accuracy overall for text and checkboxes and for
each field, checkbox confusion counts, and a list of mismatches and unavailable
results. Failed and missing scans and uncertain checkboxes count against
accuracy for every affected labeled value. Uncertain checkboxes are reported
separately from the confusion counts for definite decisions. Accuracy is a
fraction from 0 to 1, or `null` when there are no labels for that group. A card
counts as correct when all its verified fields match.
