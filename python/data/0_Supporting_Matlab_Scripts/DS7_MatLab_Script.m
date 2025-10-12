clc;
clear all;
close all;

% Uncomment the following two lines and populate the following dirs
% dir_main = '{Add EMGNet Location }\Data\1_Raw_Datasets\DS7_Grimmer';
% output_dir = '{Add EMGNet Location }\Data\2_Standardized_Data\DS7_Grimmer';

if ~exist(output_dir, 'dir')
    mkdir(output_dir);
end

% Define variable mappings for muscles
variable_names_read = {'bcf_r', 'gas_r', 'tib_r', 'rcf_r'}; % Corresponding to EMG_BF, EMG_MG, EMG_TA, EMG_RF
variable_names_write = {'EMG_BF', 'EMG_MG', 'EMG_TA', 'EMG_RF'};

% Define modes
modes = {'level_ground_walking', 'stair_ascent', 'stair_descent'};

for subject_id = 1:12 % 12 subjects participated
    % Load EMG
    load(fullfile(dir_main, 'Preprocessed', 'EMG', sprintf('EMG%d.mat', subject_id)));
    
    % Load Touchdowns
    load(fullfile(dir_main, 'Processed', 'Touchdowns', sprintf('Touchdowns%d.mat', subject_id)));

    processed_data = []; % Initialize storage for each subject's data

    % Process each mode
    for mode_idx = 1:length(modes)
        mode_name = modes{mode_idx}; % Get mode name
        
        % Select the correct touchdowns data based on the mode
        if strcmp(mode_name, 'stair_ascent')
            td_data = TD_ascent;
        elseif strcmp(mode_name, 'stair_descent')
            td_data = TD_descent;
        else
            td_data = {}; % No touchdowns needed for level ground walking
        end

        % Process `level_ground_walking` separately without touchdown data
        if strcmp(mode_name, 'level_ground_walking')
            num_samples = length(Emg{1}{1}.(variable_names_read{1}));
            time_stamp = (0:num_samples - 1)' / Emg_fs;
            
            % Initialize EMG signals for each muscle
            EMG_signals = cell(1, 4); % [EMG_RF, EMG_MG, EMG_TA, EMG_BF]
            for muscle_idx = 1:length(variable_names_read)
                muscle_name = variable_names_read{muscle_idx};
                EMG_signals{muscle_idx} = Emg{1}{1}.(muscle_name); % Adjust indices if necessary
            end
            
            % Set up columns for table
            mode_column = repmat({'level_ground_walking'}, num_samples, 1);
            end_of_recording = zeros(num_samples, 1);
            end_of_recording(end) = 1;

            % Create table for current mode data
            trial_data = table(time_stamp, EMG_signals{4}, EMG_signals{2}, EMG_signals{3}, EMG_signals{1}, ...
                               mode_column, end_of_recording, repmat({sprintf('DS7_%d', subject_id)}, num_samples, 1), ...
                               'VariableNames', {'Time_Stamp_s', 'EMG_RF', 'EMG_MG', 'EMG_TA', 'EMG_BF', 'Mode', 'End_of_Recording', 'Patient_ID'});
            
            % Append to processed data
            processed_data = [processed_data; trial_data]; %#ok<AGROW>
            continue;
        end
        
        % Process trials for ascent and descent modes
        for trial = 1:length(td_data{1}) % Adjust based on trial structure in each mode
            % Initialize EMG signals for each muscle
            EMG_signals = cell(1, 4); % [EMG_RF, EMG_MG, EMG_TA, EMG_BF]
            
            % Load raw EMG data for each muscle without filtering or processing
            for muscle_idx = 1:length(variable_names_read)
                muscle_name = variable_names_read{muscle_idx};
                EMG_signals{muscle_idx} = Emg{1}{trial}.(muscle_name); % Adjust indices if necessary
            end
            
            % Calculate the number of samples in the EMG signal
            num_samples = length(EMG_signals{1});
            time_stamp = (0:num_samples - 1)' / Emg_fs; % Time vector based on EMG sample rate

            % Interpolate touchdowns to match EMG sample rate (1111.1111 Hz)
            tdR = interp1((1:length(td_data{1}{trial}.tdR)) / 200, td_data{1}{trial}.tdR, (1:num_samples) / Emg_fs, 'linear', 'extrap');
            tdL = interp1((1:length(td_data{1}{trial}.tdL)) / 200, td_data{1}{trial}.tdL, (1:num_samples) / Emg_fs, 'linear', 'extrap');

            % Determine mode label for each stride
            if trial == 1 && (strcmp(mode_name, 'stair_ascent') || strcmp(mode_name, 'stair_descent'))
                mode_column = repmat({'level_ground_walking'}, num_samples, 1); % Label first step as level ground
            else
                mode_column = repmat({mode_name}, num_samples, 1); % Label other steps with mode name
            end
            
            % End of recording marker
            end_of_recording = zeros(num_samples, 1);
            end_of_recording(end) = 1; % Mark the end of recording for each trial
            
            % Create table for current trial
            trial_data = table(time_stamp, EMG_signals{4}, EMG_signals{2}, EMG_signals{3}, EMG_signals{1}, ...
                               mode_column, end_of_recording, repmat({sprintf('DS7_%d', subject_id)}, num_samples, 1), ...
                               'VariableNames', {'Time_Stamp_s', 'EMG_RF', 'EMG_MG', 'EMG_TA', 'EMG_BF', 'Mode', 'End_of_Recording', 'Patient_ID'});
            
            % Append to subject's processed data
            processed_data = [processed_data; trial_data]; %#ok<AGROW>
        end
    end
    
    % Save to CSV
    output_file = fullfile(output_dir, sprintf('DS7_%d.csv', subject_id));
    writetable(processed_data, output_file);
    fprintf('Data saved for subject %d in %s\n', subject_id, output_file);
end
