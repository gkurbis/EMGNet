# Import all the necessary libraries
import os
import sys
import gc
import glob
import warnings
import pandas as pd
import numpy as np
import h5py
import matplotlib.pyplot as plt
from tqdm import tqdm
import seaborn as sns
# from scipy.signal import butter, filtfilt  # Unused
# from scipy import signal  # Unused
# from scipy.io import loadmat  # Unused

warnings.simplefilter(action='ignore', category=FutureWarning)
gc.collect()

# %%


# --- DATASET LOCATION SETUP ---
# Use the preprocessed data directory in the project
dataset_location = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', 'data', '3_preprocessed'))
print(f"Using dataset location: {dataset_location}")

patient_group = "Able_Bodied"

# %% [markdown]
# ## All Dataset full preprocessing

# %%
# Define directories for all datasets
fullyprocessed_output_path = os.path.abspath(os.path.join(dataset_location, '..', '4_fully_processed'))
os.makedirs(fullyprocessed_output_path, exist_ok=True)

dataset_locations = {
    "DS_1": os.path.join(dataset_location, 'DS1_Embry'),
    "DS_2": os.path.join(dataset_location, 'DS2_Hu'),
    "DS_3": os.path.join(dataset_location, 'DS3_Camargo'),
    "DS_4": os.path.join(dataset_location, 'DS4_Wang'),
    "DS_5": os.path.join(dataset_location, 'DS5_Lencioni'),
    "DS_6": os.path.join(dataset_location, 'DS6_Schulte'),
    "DS_7": os.path.join(dataset_location, 'DS7_Grimmer')
}

# Expected columns and mapping
columns_to_keep = ['EMG_BF', 'EMG_RF', 'EMG_TA', 'EMG_MG', 'Mode', 'End_of_Recording']  # Excluding 'Patient_ID'
mode_mapping = {
    'standing': 0,
    'level_ground_walking': 1,
    'stair_ascent': 2,
    'stair_descent': 3,
    'ramp_ascent': 4,
    'ramp_descent': 5,
}

# Iterate through each dataset location with a progress bar
for dataset_name, set_location in dataset_locations.items():
    # Define an HDF5 file path for the processed dataset
    hdf5_file_path = os.path.join(fullyprocessed_output_path, f"{dataset_name}.h5")

    # Open the HDF5 file
    with h5py.File(hdf5_file_path, 'w') as hdf5_file:
        # Find all CSV files in the dataset folder
        csv_files = glob.glob(os.path.join(set_location, '*.csv'))
        
        # Process each CSV file with a progress bar
        for file_path in tqdm(csv_files, desc=f"Processing {dataset_name} CSV files"):
            # Load the CSV file
            df = pd.read_csv(file_path)

            # Rename 'End of Recording' to 'End_of_Recording' if it exists
            df.rename(columns={'End of Recording': 'End_of_Recording'}, inplace=True)

            # Filter only the necessary columns (excluding 'Patient_ID') and make sure they are in the correct order
            df = df[columns_to_keep]

            # Map the mode labels to an int value, assigning -1 to any unmapped entries
            df['Mode'] = df['Mode'].map(mode_mapping).fillna(-1).astype(int)

            # Ensure the EMG columns are in the correct order and convert to float16
            emg_columns = ['EMG_BF', 'EMG_RF', 'EMG_TA', 'EMG_MG']
            df[emg_columns] = df[emg_columns].fillna(0).astype('float16')

            # Convert 'End_of_Recording' column to int
            df['End_of_Recording'] = df['End_of_Recording'].astype(int)

            # Extract patient ID from the file name to use as the dataset name
            patient_id = os.path.splitext(os.path.basename(file_path))[0]

            # Create a dataset in HDF5 for the patient data
            hdf5_file.create_dataset(
                patient_id,
                data=df.to_numpy(),
                dtype='float16',
                compression="gzip",  # Optional: apply gzip compression
                chunks=True
            )
    print(f"Dataset {dataset_name} processed and saved to {hdf5_file_path}")

print("All datasets processed and saved to HDF5 files.")

# %% [markdown]
# ## Full Datasets Composition (Pre-Windowing):
# "Other" classes included in distribution

# %%
# ...existing code...

# Define file paths
processed_data_folder = fullyprocessed_output_path

# Dataset Summary
def plot_dataset_summary(processed_data_folder):
    mode_counts = {}
    total_time = 0
    patient_counts = {}
    dataset_counts = {}

    # Traverse each HDF5 file in the processed data folder
    for file in tqdm(os.listdir(processed_data_folder), desc="Processing HDF5 files", unit="file"):
        if file.endswith('.h5'):
            file_path = os.path.join(processed_data_folder, file)

            # Open the HDF5 file
            with h5py.File(file_path, 'r') as hdf5_file:
                # Process each patient dataset within the HDF5 file
                for patient_id in hdf5_file.keys():
                    patient_data = hdf5_file[patient_id][:]
                    df = pd.DataFrame(patient_data, columns=['EMG_TA', 'EMG_BF', 'EMG_MG', 'EMG_RF', 'Mode', 'End_of_Recording'])

                    # Convert 'Mode' column to int if it isn't already
                    df['Mode'] = df['Mode'].astype(int)

                    # Update patient data count
                    if patient_id not in patient_counts:
                        patient_counts[patient_id] = 0
                    patient_counts[patient_id] += len(df)

                    # Extract dataset ID prefix and update dataset count
                    dataset_id = patient_id.split('_')[0]
                    if dataset_id not in dataset_counts:
                        dataset_counts[dataset_id] = 0
                    dataset_counts[dataset_id] += len(df)

                    # Calculate the time span assuming 'End_of_Recording' is cumulative time or a similar identifier
                    # time_span = df['End_of_Recording'].iloc[-1] - df['End_of_Recording'].iloc[0]  # Unused
                    total_time += len(df)/1000

                    # Count the occurrences of each mode
                    for mode in df['Mode'].unique():
                        mode_time = df[df['Mode'] == mode]['End_of_Recording'].count()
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

    # Convert dataset counts to DataFrame and calculate percentages
    dataset_df = pd.DataFrame(list(dataset_counts.items()), columns=['Dataset_ID', 'Data Points'])
    dataset_df['Percentage'] = (dataset_df['Data Points'] / dataset_df['Data Points'].sum()) * 100

    # Plot Mode distribution, Patient data distribution, and Dataset source distribution
    plt.figure(figsize=(18, 12))

    # Bar plot of Mode distribution
    plt.subplot(2, 2, 1)
    sns.barplot(x='Mode', y='Count', data=mode_df)
    plt.title('Distribution of Modes')

    # Pie chart of Mode distribution
    plt.subplot(2, 2, 2)
    plt.pie(mode_df['Percentage'], labels=mode_df['Mode'], autopct='%1.1f%%', startangle=140)
    plt.title('Percentage of Each Mode')

    # Pie chart for patient data distribution
    plt.subplot(2, 2, 3)
    plt.pie(patient_df['Percentage'], labels=patient_df['Patient_ID'], autopct='%1.1f%%', startangle=140)
    plt.title('Patient Data Distribution')

    # Pie chart for dataset distribution based on Dataset ID prefix
    plt.subplot(2, 2, 4)
    plt.pie(dataset_df['Percentage'], labels=dataset_df['Dataset_ID'], autopct='%1.1f%%', startangle=140)
    plt.title('Data Distribution by Dataset ID')

    # Print total time
    print(f'Total Time in Dataset: {total_time / 60:.2f} minutes')

    # Print patient data distribution
    print(f'Total number of patients: {len(patient_counts)}')
    print("Distribution of data points per patient:")
    print(patient_df)

    plt.tight_layout()
    plt.show()



# Plot Dataset Summary
plot_dataset_summary(processed_data_folder)


