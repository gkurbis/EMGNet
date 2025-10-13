# Scripts Directory

This folder contains Python scripts for data processing, feature extraction, and model training used in this project.



## Setting Up or Reactivating the Virtual Environment

1. Open a terminal in the project root directory (`EMGNet`).

2. If you have not created a virtual environment yet, run:
   
   ```powershell
   python -m venv venv
   ```

3. To activate the virtual environment (every time you return to work on the project), run:
   
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```

4. If this is your first time setting up, install the required packages (from the project root):
   
   ```powershell
   pip install -r scripts/requirements.txt
   ```

## Running Scripts

After activating the environment, you can run any script in this directory using:

```powershell
python scripts/your_script.py
```

Replace `your_script.py` with the name of the script you want to run (relative to the `scripts` folder).
