# 🦦 Otter-Scope

Otter-Scope is a computer-vision application that monitors multiple aquarium livestreams and automatically switches to a feed where a **Southern Sea Otter** is detected.

## Features

* YOLO-based sea otter detection
* Multiple YouTube livestreams
* Automatic feed switching
* Manual feed selection
* Local web interface
* Designed for touchscreen/Raspberry Pi deployment

## How It Works

Otter-Scope periodically analyzes frames from each configured livestream using a YOLO object-detection model. It compares the detection results and selects the feed with the strongest otter detection.

```text
YouTube Streams
      ↓
   yt-dlp
      ↓
YOLO Detection
      ↓
Feed Scoring
      ↓
Best Otter Feed
```

The web interface displays the selected YouTube livestream while the Python backend handles detection in the background.

## Setup

Install the required Python packages:

```bash
py -3.11 -m pip install -r requirements.txt
```

Place the YOLO model at:

```text
models/sea_otters.pt
```

Configure the monitored livestreams in:

```text
feeds.json
```

Then start the application:

```bash
py -3.11 -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Open:

```text
http://127.0.0.1:8000
```


OR, to compile as a .exe using PyInstaller:

```powershell
cd Otter-Scope

py -3.11 -m PyInstaller --clean --onedir --name OtterScope --icon "assets\otterscope_logo.ico" --exclude-module pkg_resources --add-data "models;models" --add-data "templates;templates" --add-data "config\feeds.json;config" main.py
```

## Configuration

Detection settings such as scan frequency and confidence thresholds can be adjusted in `main.py`.

The monitored feeds are configured separately in `feeds.json`, making it easy to add or remove livestreams.

## Model

Otter-Scope currently uses the **Southern Sea Otter Tracking** model from [OceanCV](https://huggingface.co/OceanCV/Southern_Sea_Otter_Tracking).

## Project Structure

```text
Otter-Scope/
├── main.py
├── feeds.json
├── requirements.txt
├── README.md
├── models/
├── templates/
```

## Current Status

🚧 **Work in Progress**

The core detection, feed switching, and web interface are working. Future development will focus on improving reliability, detection accuracy, and Raspberry Pi deployment.

## License

MIT

---

*Built to make sure you never miss an otter.* 🦦
