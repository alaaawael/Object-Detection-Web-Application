# Object Detection Web Application

Upload a photo in the browser and get it back with every object YOLOv3 can find boxed and labelled.

![Detection result](images/object-detection-result.png)

The result page for the sample `office.jpg` image, with YOLOv3 boxes drawn around the people, chairs, monitors and other objects it found.

## What it does

A small web app around a pre-trained YOLOv3 model. You choose an image, the server runs detection on it, draws bounding boxes with class names and confidence scores, saves the processed image, and shows it back to you. Detection runs on the 80 COCO classes, so it recognises people, cars, bottles, laptops, chairs and so on.

The detector itself is a pre-trained YOLOv3, so the work here is in making it hold up on real images: tuning confidence and IoU so the boxes are readable rather than noisy, handling odd formats and sizes, and putting the whole thing behind a page anyone can use without a terminal.

## Features

- Upload JPG, PNG or JFIF images up to 16 MB
- YOLOv3 detection on 80 COCO classes with configurable confidence and IoU thresholds
- Bounding boxes with class label and confidence drawn onto the image
- Processed images saved to an output folder and shown on a result page
- The model is loaded once at startup, not on every request
- Input validation with a clear error message for the wrong file type or size

## Tech stack

- Python 3.10 to 3.12
- Flask 2.0 and Werkzeug
- TensorFlow 2.8 in graph mode (`tf.compat.v1`) running the YOLOv3 weights
- OpenCV, Pillow, NumPy
- HTML, CSS and Jinja templates

## Project structure

```
Object-Detection-Web-Application/
├── app.py                 # Flask app: routes, upload handling, model setup
├── object_detection.py    # YOLOv3 model, weight loading, box drawing
├── templates/
│   ├── index.html         # upload page
│   └── result.html        # result page
├── static/
│   └── styles.css         # shared styles
├── images/                # screenshots used by this README
├── coco.names             # the 80 COCO class names
├── futur.ttf              # font used for labels
├── requirements.txt       # pinned dependencies
├── office.jpg             # sample image
├── uploads/               # incoming files (created at runtime)
└── output/                # processed files (created at runtime)
```

`app.py` renders both pages with `render_template`, so they live in `templates/`, and `styles.css` sits in `static/` so Flask serves it at `/static/styles.css`.

## Setup

```bash
git clone https://github.com/alaaawael/Object-Detection-Web-Application.git
cd Object-Detection-Web-Application

python -m venv venv
# Windows: venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

pip install -r requirements.txt
```

Then:

1. Download the YOLOv3 weights (about 237 MB) and put `yolov3.weights` in the project root next to `app.py`:
   ```
   https://pjreddie.com/media/files/yolov3.weights
   ```
2. `coco.names` is already in the repository and must stay in the root.

This project needs **Python 3.10, 3.11 or 3.12**; the pinned versions have wheels for all three. The model is graph-mode TensorFlow code, so `app.py` sets `TF_USE_LEGACY_KERAS=1` and the requirements include `tf-keras`: TensorFlow 2.16 ships Keras 3, which cannot run this model. No system packages are needed beyond the Python ones.

## Usage

```bash
python app.py
```

Open `http://localhost:5000`, choose `office.jpg` from the repository and press upload. The result page shows the image with boxes drawn around each detected object, and the processed file is written to `output/detected_office.jpg`.

Tuning lives in `app.py`:

| Setting | Value | What it changes |
| --- | --- | --- |
| `model_size` | `(416, 416)` | Input resolution. Higher is more accurate and slower |
| `confidence_threshold` | `0.5` | Lower shows more boxes, including weak guesses |
| `iou_threshold` | `0.5` | How aggressively overlapping boxes are merged |
| `max_output_size` | `10` | Maximum boxes drawn per image |
| `MAX_CONTENT_LENGTH` | `16 MB` | Largest accepted upload |

Debug mode is on (`debug=True`). Turn it off before putting this anywhere public.

## What I learned

- Running a model in TensorFlow graph mode and feeding it a single image at inference time.
- Handling file uploads safely: extension check, size limit, separate upload and output folders.
- Initialising a model once at startup so a request only pays for inference.
- Drawing on images with OpenCV and handing the result back through a web page.

## What is next

- Move detection to a background job so a large image does not block the request.
- Add a short video or webcam option, reusing the same drawing code.
- Dockerise the app and mount the weights as a volume instead of keeping them local.
- Deploy it and add the live URL at the top of this README.
- Add a test that uploads the sample image and asserts at least one box comes back.

## License

MIT.
