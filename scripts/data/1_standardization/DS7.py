# Import all necessary libraries
import os
import gc
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy import signal

warnings.simplefilter(action='ignore', category=FutureWarning)
gc.collect()

# --- DATASET LOCATION SETUP ---
# Use project-relative paths only
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
dataset_location = os.path.join(project_root, 'data')
print(f"Using dataset location: {dataset_location}")

# %% [markdown]
# ## Standardize Dataset 

# %%
### Matlab data converted to standardized CSV format using supporting DS7 script. ###
### SEE MATLAB SCRIPT FOR DETAILS ####

# %% [markdown]
# ## Preprocess Data 

# %%

# Define directories (project-relative)
standardized_input_path = os.path.join(dataset_location, "2_standardized", "DS7_Grimmer")
processed_output_path = os.path.join(dataset_location, "3_preprocessed", "DS7_Grimmer")
os.makedirs(processed_output_path, exist_ok=True)

# Initialize tqdm progress bar for each file in the input directory
for file in tqdm(os.listdir(standardized_input_path), desc="Processing files"):
    if file.endswith('.csv'):
        # Construct the full file path
        file_path = os.path.join(standardized_input_path, file)
        
        # Load the raw data file into a DataFrame
        df = pd.read_csv(file_path)

        # Check for NaNs after loading the CSV
        if df.isnull().values.any():
            df.fillna(method='ffill', inplace=True)
            print(f"NaN values present after loading CSV for file, replaced with nearest value: {file_path}")

        emg_columns = [col for col in df.columns if 'EMG' in col]

        # Resample EMG columns using resample method for slight frequency adjustment
        resampled_data = {}
        target_samples = int(len(df) * (1000 / 1111))  # Calculate target sample length based on new rate
        for col in emg_columns:
            resampled_data[col] = signal.resample(df[col].values, target_samples)

        # Create a new DataFrame for the resampled data
        resampled_df = pd.DataFrame(resampled_data)

        # Resample the 'Time Stamp(s)' column to match the new sample rate
        resampled_df['Time Stamp(s)'] = np.arange(0, len(resampled_df) * 0.001, 0.001)[:len(resampled_df)]

        # Align the 'Mode', 'Patient_ID', 'Transition', 'End_of_Recording' with the new time stamps
        resampled_df['Mode'] = pd.cut(resampled_df['Time Stamp(s)'], bins=len(df), labels=df['Mode'], ordered=False)
        resampled_df['Patient_ID'] = pd.cut(resampled_df['Time Stamp(s)'], bins=len(df), labels=df['Patient_ID'], ordered=False)
        if 'Transition' in df.columns:
            resampled_df['Transition'] = pd.cut(resampled_df['Time Stamp(s)'], bins=len(df), labels=df['Transition'].ffill().bfill(), ordered=False)
        resampled_df['End_of_Recording'] = pd.cut(resampled_df['Time Stamp(s)'], bins=len(df), labels=df['End_of_Recording'].fillna(0), ordered=False)

        # Convert categorical columns back to their original dtype
        resampled_df['Mode'] = resampled_df['Mode'].astype(df['Mode'].dtype)
        resampled_df['Patient_ID'] = resampled_df['Patient_ID'].astype(df['Patient_ID'].dtype)
        if 'Transition' in df.columns:
            resampled_df['Transition'] = resampled_df['Transition'].astype(df['Transition'].dtype)
        resampled_df['End_of_Recording'] = resampled_df['End_of_Recording'].astype(df['End_of_Recording'].dtype)

        # Apply 40-400 Hz bandpass filter and 59-61 Hz notch filter to EMG data
        bandpass_filter = signal.butter(10, [40, 400], 'bandpass', fs=1000, output='sos')
        notch_filter = signal.butter(10, [59, 61], 'bandstop', fs=1000, output='sos')
        
        for col in emg_columns:
            resampled_df[col] = signal.sosfilt(bandpass_filter, resampled_df[col])
            resampled_df[col] = signal.sosfilt(notch_filter, resampled_df[col])

        # Fully rectify the data
        for col in emg_columns:
            resampled_df[col] = np.abs(resampled_df[col])   

        # Normalization - mean dynamic method
        level_ground_df = resampled_df[resampled_df['Mode'].isin(['level_ground_walking', 'Level Ground'])]
        
        for col in emg_columns:
            mean_amplitude = level_ground_df[col].mean()
            resampled_df[col] = resampled_df[col] / mean_amplitude

        # Save the processed data to the output folder
        new_file_path = os.path.join(processed_output_path, file)
        resampled_df.to_csv(new_file_path, index=False)

        print(f"Processed data saved to {new_file_path}")


# %% [markdown]
# ## Summarize Datasets Composition 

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


