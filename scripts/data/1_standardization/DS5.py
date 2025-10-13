# %% [markdown]
# ## Imports

# Import all necessary libraries
import os
import gc
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy import signal
from scipy.io import loadmat

warnings.simplefilter(action='ignore', category=FutureWarning)
gc.collect()

# --- DATASET LOCATION SETUP ---
# Use project-relative paths only
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
dataset_location = os.path.join(project_root, 'data')
print(f"Using dataset location: {dataset_location}")

# %%
from scipy.io import loadmat


# Define directories (project-relative)
dataset_input_path = os.path.join(dataset_location, "1_raw", "DS5_Lencioni", "All_Subjects")
standardized_output_path = os.path.join(dataset_location, "2_standardized", "DS5_Lencioni")

# Create the standardized data directory if it does not exist
os.makedirs(standardized_output_path, exist_ok=True)

# Loop over each patient file with a progress bar
for file in tqdm(os.listdir(dataset_input_path), desc="Processing .mat files"):
    if file.endswith('.mat'):
        # Load the .mat file
        mat_contents = loadmat(os.path.join(dataset_input_path, file))
        # Extract the subject name from the file name (e.g., 'Subject1' from 'Subject1.mat')
        subject_name = file.split('.')[0]
        
        # Initialize a list to store the processed rows
        processed_rows = []
        
        # Loop over each row in data
        for i in range(mat_contents['s']['Data'][0][0].shape[1]):
            data = mat_contents['s']['Data'][0][0]
            for row in data:
                # Extract the emg_data; each muscle corresponds to a row in the emg_data
                emg_data = row['EMG'][i]
                emg_ta = emg_data[0]
                emg_mg = emg_data[2]
                emg_rf = emg_data[4]
                emg_bf = emg_data[6]

                # Ensure 'Task' is a scalar value
                task = row['Task'][i] 

                # Create an array for 'Mode'
                mode = np.full(len(emg_ta), task)
                
                # Create arrays for 'End_of_Recording' and 'Patient_ID'
                end_of_recording = np.zeros(len(emg_ta))
                end_of_recording[-1] = 1  # Set the last value to 1
                patient_id = np.full(len(emg_ta), f'DS5_{subject_name}')
                
                # Append each row of data to the processed_rows list
                for j in range(len(emg_ta)):
                    processed_rows.append({
                        'EMG_TA': emg_ta[j],
                        'EMG_MG': emg_mg[j],
                        'EMG_RF': emg_rf[j],
                        'EMG_BF': emg_bf[j],
                        'Mode': mode[j],
                        'End_of_Recording': end_of_recording[j],
                        'Patient_ID': patient_id[j]
                    })
        
        # Convert the list of dictionaries to a DataFrame
        df = pd.DataFrame(processed_rows)

        # Calculate the time stamp in seconds and add it
        time_stamp = np.arange(0, len(df['Mode'])) / 1000  # Convert sampling rate from Hz to seconds
        df['Time Stamp(s)'] = time_stamp

        # Replace the 'Mode' column labels with standardized labels
        mode_mapping = {
            'Walking': 'level_ground_walking',
            'ToeWalking': 'level_ground_walking',
            'HeelWalking': 'level_ground_walking',
            'StepUp': 'stairs_ascent',
            'StepDown': 'stair_descent'
        }
        df['Mode'] = df['Mode'].str.strip().apply(lambda x: mode_mapping.get(x, x))
        
        # Define the output CSV file path
        output_csv_file = os.path.join(standardized_output_path, f'DS5_{file.split(".")[0]}.csv')
        
        # Save the DataFrame to a CSV file
        df.to_csv(output_csv_file, index=False)
        # print(f"CSV file '{output_csv_file}' created successfully.")

# %% [markdown]
# ## Preprocess Data 

# %% [markdown]
# ### 1. Band-Pass Filter EMG Data
# - **Objective:** Remove noise and artifacts outside the 20-500Hz range.
# - **Procedure:**
#   - Use a 4th order Butterworth band-pass filter.
#   - Apply the filter to each EMG column.
# 
# ### 2. Adjust Sampling Rate
# - **Objective:** Ensure all data is sampled at 1000Hz.
# - **Procedure:**
#   - If the current sampling rate is less than 1000Hz, interpolate the data to 1000Hz.
#   - If the current sampling rate is greater than 1000Hz, downsample the data to 1000Hz.
#   - Update the time stamps accordingly.
# 
# ### 3. Rectify EMG Data
# - **Objective:** Convert all EMG signal values to positive by taking the absolute value.
# - **Procedure:** Identify EMG columns and apply absolute value transformation.
# 
# ### 4. Min-Max Normalize EMG Data
# - **Objective:** Scale the EMG signals to a range of [0, 1].
# - **Procedure:** Identify EMG columns and apply Min-Max normalization formula.
# 

# %%

# Define directories (project-relative)
standardized_input_path = os.path.join(dataset_location, "2_standardized", "DS5_Lencioni")
processed_output_path = os.path.join(dataset_location, "3_preprocessed", "DS5_Lencioni")
os.makedirs(processed_output_path, exist_ok=True)

# List all CSV files in the directory and subdirectories
csv_files = [os.path.join(root, file) for root, _, files in os.walk(standardized_input_path) for file in files if file.endswith('.csv')]

# Initialize tqdm progress bar for file processing
for file_path in tqdm(csv_files, desc="Processing files"):
    # Load the raw data file to df
    df = pd.read_csv(file_path)

    # Filter data 40-400 Hz bandpass filter for emg data
    bandpass_filter = signal.butter(10, [40, 400], 'bandpass', fs=1000, output='sos')
    # Notch Filter at 49-51 Hz (for 50 Hz power line noise in Italy)
    notch_filter = signal.butter(10, [49, 51], 'bandstop', fs=1000, output='sos')
    
    emg_columns = [col for col in df.columns if 'EMG' in col]
    for col in emg_columns:
        df[col] = signal.sosfilt(bandpass_filter, df[col])
        df[col] = signal.sosfilt(notch_filter, df[col])

    # Fully rectify the data
    for col in emg_columns:
        df[col] = np.abs(df[col])   

    # Normalization - mean dynamic method
    # Filter data for level ground walking modes
    level_ground_df = df[df['Mode'].isin(['level_ground_walking', 'Level Ground'])]
    
    for col in emg_columns:
        # Calculate the mean EMG amplitude for the current muscle
        mean_amplitude = level_ground_df[col].mean()
        df[col] = df[col] / mean_amplitude

    # Save the processed data to the processed_data_folder
    relative_path = os.path.relpath(file_path, standardized_input_path)
    new_file_path = os.path.join(processed_output_path, relative_path)

    os.makedirs(os.path.dirname(new_file_path), exist_ok=True)
    df.to_csv(new_file_path, index=False)

    # print(f"Processed data saved to {new_file_path}")

# %% [markdown]
# ## Summarize Datasets Composition
#     

# %%
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# Define file paths (project-relative)
processed_data_folder = processed_output_path

# Dataset Summary
def plot_dataset_summary(processed_data_folder):
    mode_counts = {}
    total_time = 0
    patient_counts = {}
    
    # Iterate through all processed files with a progress bar
    for root, _, files in os.walk(processed_data_folder):
        for file in tqdm(files, desc="Processing files", unit="file"):
            if file.endswith('.csv'):
                file_path = os.path.join(root, file)
                df = pd.read_csv(file_path)
                
                # Update patient data count based on 'Patient_ID' column
                for patient_id, group in df.groupby('Patient_ID'):
                    if patient_id not in patient_counts:
                        patient_counts[patient_id] = 0
                    patient_counts[patient_id] += len(group)
                
                # Calculate the time span of this file
                time_span = df['Time Stamp(s)'].iloc[-1] - df['Time Stamp(s)'].iloc[0]
                total_time += time_span
                
                # Count the occurrences of each mode
                for mode in df['Mode'].unique():
                    mode_time = df[df['Mode'] == mode]['Time Stamp(s)'].count()
                    if mode in mode_counts:
                        mode_counts[mode] += mode_time
                    else:
                        mode_counts[mode] = mode_time
    
    # Convert mode counts to DataFrame
    mode_df = pd.DataFrame(list(mode_counts.items()), columns=['Mode', 'Count'])
    mode_df['Percentage'] = (mode_df['Count'] / mode_df['Count'].sum()) * 100
    
    # Convert patient counts to DataFrame and calculate percentages
    patient_df = pd.DataFrame(list(patient_counts.items()), columns=['Patient_ID', 'Data Points'])
    patient_df['Percentage'] = (patient_df['Data Points'] / patient_df['Data Points'].sum()) * 100
    
    # Plot Mode distribution and Patient data distribution
    plt.figure(figsize=(15, 10))
    
    # Bar plot of Mode distribution
    plt.subplot(2, 2, 1)
    sns.barplot(x='Mode', y='Count', data=mode_df)
    plt.title('Distribution of Modes')
    
    # Pie chart of Mode distribution
    plt.subplot(2, 2, 2)
    plt.pie(mode_df['Percentage'], labels=mode_df['Mode'], autopct='%1.1f%%', startangle=140)
    plt.title('Percentage of Each Mode')
    
    # Pie chart for patient data distribution
    plt.subplot(2, 1, 2)
    plt.pie(patient_df['Percentage'], labels=patient_df['Patient_ID'], autopct='%1.1f%%', startangle=140)
    plt.title('Patient Data Distribution')
    
    plt.tight_layout()
    plt.show()
    
    # Print total time
    print(f'Total Time in Dataset: {total_time / 60:.2f} minutes')
    
    # Print patient data distribution
    print(f'Total number of patients: {len(patient_counts)}')
    print("Distribution of data points per patient:")
    print(patient_df)

# Plot Dataset Summary
plot_dataset_summary(processed_data_folder)


