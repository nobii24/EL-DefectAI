# Setup On Another Laptop

Copy this project folder to the other laptop. Do not depend on the copied `venv`
folder; create a fresh environment there.

## Linux / Ubuntu / macOS

```bash
bash setup.sh
./venv/bin/python server.py
```

## Windows

```bat
setup.bat
venv\Scripts\python server.py
```

After the server starts, open:

```text
http://127.0.0.1:5000
```

Make sure the model files and data files are copied with the folder, especially
`model.pth`, `industrial_detector_latest.pth`, `database/`, `dataset/`, and
`history.csv` if you want the same saved records.


python3 -m venv venv
source venv/bin/activate

python server.py

Username: admin/userX
Password: admin123/user123

# Check image quality
python utils.py --image dataset/Defect/cell0171.png

# Run demo (saves a fake entry + shows table + stats)
python utils.py

# Show history table
python utils.py --history

# Show stats summary
python utils.py --stats

# Clear all history
python utils.py --clear

python phase1_model.py

venv/bin/python phase1_model.py

venv/bin/python evaluate_pipeline_accuracy.py --pipeline local
venv/bin/python evaluate_pipeline_accuracy.py --pipeline industrial


python gradcam.py --auto.
python gradcam.py --image dataset/Defect/cell0077.png

python analysis.py --auto
python analysis.py --image dataset/Defect/cell0171.png
