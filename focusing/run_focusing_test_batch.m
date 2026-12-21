function run_focusing_test_batch(homogeneous_sos_m_s)
% With no argument, run the original GT, NN and Water batch.
update_existing = nargin > 0;
if update_existing
    validateattributes(homogeneous_sos_m_s,{'numeric'},{'scalar','real','finite','positive'});
end
%% 1. Settings
% Run one MATLAB process per output folder. Keep this folder to resume.
folder = fileparts(mfilename('fullpath')); root = fileparts(folder);
addpath(folder);
checkpoint_file = fullfile(root,'model','reference_run','best.pt');
output_folder = fullfile(folder,'test_results_attention');
sample_ids = [];                      % Empty = every sample in the frozen test split
focal_points_m = [0 0; 0 .025; 0 .05; .025 0; .05 0];
focal_half_width_m = 10e-3;            % Half width of square focal ROI
initial_pressure_pa = 1;
arrival_margin_us = 4;
focal_tail_us = 10;
solver = 'kspaceFirstOrder2DG';
python_executable = getenv('TCFUS_PYTHON');
if isempty(python_executable), python_executable = 'python'; end

if update_existing
    saved = load(fullfile(output_folder,'settings.mat'),'settings');
    settings = saved.settings;
    checkpoint_file = settings.checkpoint_file;
    sample_ids = settings.sample_ids;
    focal_points_m = settings.focal_points_m;
    focal_half_width_m = settings.focal_half_width_m;
    initial_pressure_pa = settings.initial_pressure_pa;
    arrival_margin_us = settings.arrival_margin_us;
    focal_tail_us = settings.focal_tail_us;
    solver = settings.solver;
end

%% 2. Freeze the run settings and build the list of sample-target jobs
[run_folder,checkpoint_name] = fileparts(checkpoint_file);
if ~update_existing
    assert(strcmp(checkpoint_name,'best') && isfile(checkpoint_file),'Set checkpoint_file to your best.pt.');
end
manifest = readtable(fullfile(run_folder,'manifest.csv'),'TextType','string');
available = manifest(manifest.split=="test",:);
if isempty(sample_ids), sample_ids = available.sample_id'; end
sample_ids = unique(sample_ids(:)','stable');
assert(~isempty(sample_ids) && all(ismember(sample_ids,available.sample_id)),'Select IDs from the test split.');
split_info = jsondecode(fileread(fullfile(run_folder,'split_info.json')));
if ~update_existing
checkpoint_info = dir(checkpoint_file);
settings = struct('checkpoint_file',checkpoint_file,'checkpoint_bytes',checkpoint_info.bytes, ...
    'checkpoint_modified',checkpoint_info.datenum,'manifest_sha256',split_info.manifest_sha256, ...
    'sample_ids',sample_ids,'focal_points_m',focal_points_m, ...
    'focal_half_width_m',focal_half_width_m,...
    'initial_pressure_pa',initial_pressure_pa,'arrival_margin_us',arrival_margin_us, ...
    'focal_tail_us',focal_tail_us,'solver',solver);
else
    assert(strcmp(settings.manifest_sha256,split_info.manifest_sha256),'Saved manifest fingerprint differs.');
end
prediction_folder = fullfile(output_folder,'predictions');
scratch_folder = fullfile(output_folder,'scratch');
job_folder = fullfile(output_folder,'jobs');
if ~isfolder(prediction_folder), mkdir(prediction_folder); end
if ~isfolder(scratch_folder), mkdir(scratch_folder); end
if ~isfolder(job_folder), mkdir(job_folder); end
settings_file = fullfile(output_folder,'settings.mat');
if isfile(settings_file)
    previous = load(settings_file,'settings');
    assert(isequaln(settings,previous.settings),'Settings changed. Choose a new output folder.');
else
    save([settings_file '.tmp'],'settings','-mat');
    [ok,message] = movefile([settings_file '.tmp'],settings_file,'f');
    assert(ok,'%s',message);
end
result_files = strings(numel(sample_ids),size(focal_points_m,1));
for sample_index = 1:numel(sample_ids)
    for focal_index = 1:size(focal_points_m,1)
        result_files(sample_index,focal_index) = fullfile(job_folder, ...
            sprintf('sample_%04d_target_%02d.mat',sample_ids(sample_index),focal_index));
    end
end

%% 3. Predict missing samples using the existing inference companion
missing_ids = sample_ids(~isfile(fullfile(prediction_folder,compose('prediction_%04d.mat',sample_ids))));
if ~update_existing && ~isempty(missing_ids)
    staged_predictions = fullfile(output_folder,'prediction_staging');
    if ~isfolder(staged_predictions), mkdir(staged_predictions); end
    request = struct('checkpoint',checkpoint_file,'split','test','allow_final_test',true, ...
        'sample_ids',missing_ids,'output_folder',staged_predictions);
    request_file = fullfile(output_folder,'prediction_request.json');
    fid = fopen(request_file,'w');
    assert(fid>=0,'Cannot write prediction request.');
    fprintf(fid,'%s',jsonencode(request)); fclose(fid);
    companion = fullfile(root,'inference','predict_selected.py');
    [status,message] = system(sprintf('"%s" -B "%s" "%s" 2>&1',python_executable,companion,request_file));
    fprintf('%s\n',message);
    assert(status==0,'Prediction failed.');
    for sample_id = missing_ids
        name = sprintf('prediction_%04d.mat',sample_id);
        [ok,message] = movefile(fullfile(staged_predictions,name),fullfile(prediction_folder,name),'f');
        assert(ok,'%s',message);
    end
end

for sample_index = 1:numel(sample_ids)
    sample_id = sample_ids(sample_index);
    pending = ~isfile(result_files(sample_index,:));
    if update_existing
        for focal_index = reshape(find(~pending),1,[])
            saved = load(result_files(sample_index,focal_index),'job');
            job = saved.job;
            if job.status ~= "complete", continue; end
            if isfield(job,'homogeneous_sos_m_s')
                assert(job.homogeneous_sos_m_s == homogeneous_sos_m_s, ...
                    'An existing job uses a different homogeneous sound speed.');
            else
                pending(focal_index) = true;
            end
        end
        pending = pending & isfile(result_files(sample_index,:));
    end
    if ~any(pending), continue; end
    %% 4. Recorded acquisition and original acoustic maps; no new pulse/filtering
    row = available(available.sample_id==sample_id,:);
    data = load(fullfile(root,split_info.data_folder,row.filename), ...
        'acquisition','target_file','x_m','y_m','skull_mask');
    acquisition = data.acquisition;
    ground_truth = load(fullfile(root,'data','acoustic_maps', ...
        sprintf('sdata_%04d.mat',sample_id)), ... 
        'SoS_Val','Den_Val','ACoeff_Val','APower_Val','XArr','YArr');
    prediction = load(fullfile(prediction_folder,sprintf('prediction_%04d.mat',sample_id)));
    x_m = double(data.x_m(:)); y_m = double(data.y_m(:));
    assert(isequal(size(ground_truth.SoS_Val),double(acquisition.grid_size(:)')),'GT grid mismatch.');
    assert(max(abs(x_m-double(ground_truth.XArr(:))))<1e-10 && ...
        max(abs(y_m-double(ground_truth.YArr(:))))<1e-10,'GT axes mismatch.');
    assert(isequal(logical(prediction.mask),logical(data.skull_mask)) && ...
        max(abs(prediction.x_m(:)-x_m))<1e-10 && max(abs(prediction.y_m(:)-y_m))<1e-10,'Prediction axes/mask mismatch.');
    medium_gt.sound_speed = double(ground_truth.SoS_Val);
    medium_gt.density = double(ground_truth.Den_Val);
    medium_gt.alpha_coeff = double(ground_truth.ACoeff_Val);
    medium_gt.alpha_power = double(ground_truth.APower_Val);
    if medium_gt.alpha_power==1
        medium_gt.alpha_power = 1.5; medium_gt.alpha_mode = 'no_dispersion';
    elseif isfield(medium_gt,'alpha_mode')
        medium_gt = rmfield(medium_gt,'alpha_mode');
    end
    bone = logical(data.skull_mask);
    c_water = median(medium_gt.sound_speed(~bone));

    medium_nn = medium_gt;
    medium_nn.sound_speed(bone) = double(prediction.predicted_sos_m_s(bone));
    medium_nn.density(bone) = 1904;
    medium_nn.alpha_coeff(bone) = 19.4;
    medium_nn.alpha_power = 1.8;
    if isfield(medium_nn, 'alpha_mode')
        medium_nn = rmfield(medium_nn, 'alpha_mode');
    end
    
    if update_existing
        medium_homogeneous = medium_nn;
        medium_homogeneous.sound_speed(bone) = homogeneous_sos_m_s;
    end
    medium_water = medium_gt;
    medium_water.sound_speed(:) = c_water;
    medium_water.density(:) = median(medium_gt.density(~bone));
    medium_water.alpha_coeff(:) = median(medium_gt.alpha_coeff(~bone));
    assert(all(isfinite(medium_nn.sound_speed(:))) && all(medium_nn.sound_speed(:)>0),'Invalid predicted SoS; do not silently clip.');
    dt_s = double(acquisition.dt); pulse = double(acquisition.source_waveform(:)');
    pulse_time_s = (0:numel(pulse)-1)*dt_s; pulse_duration_s = pulse_time_s(end);
    kgrid = kWaveGrid(numel(x_m),double(acquisition.dx),numel(y_m),double(acquisition.dx));
    assert(max(abs(kgrid.x_vec-x_m))<1e-10 && max(abs(kgrid.y_vec-y_m))<1e-10,'k-Wave axes mismatch.');
    positions_m = double(acquisition.positions);
    [ring_mask,element_to_grid,grid_to_element] = cart2grid(kgrid,positions_m);
    assert(nnz(ring_mask)==acquisition.N,'Overlapping elements.');
    ring_indices = find(ring_mask); % Binary source rows follow these linear indices
    [ring_ix,ring_iy] = ind2sub(size(ring_mask),ring_indices(element_to_grid));
    snapped_positions_m = [x_m(ring_ix)'; y_m(ring_iy)'];
    c_min = min([medium_gt.sound_speed(:);medium_nn.sound_speed(:)]);
    c_max = max([medium_gt.sound_speed(:);medium_nn.sound_speed(:)]);
    if update_existing
        c_min = min(c_min,homogeneous_sos_m_s);
        c_max = max(c_max,homogeneous_sos_m_s);
    end
    assert(c_max*dt_s/acquisition.dx<=0.3,'CFL exceeds original design limit.');
    input_args = {'PMLInside',false,'PMLSize',double(acquisition.pml_size), ...
        'PMLAlpha',2,'PlotSim',false,'PlotPML',false,'DataPath',scratch_folder};

    for focal_index = reshape(find(pending),1,[])
        %% 5. Virtual focal point and focal region, in saved [x,y] coordinates
        job = struct('status',"complete",'sample_id',sample_id,'subject_id',row.subject_id, ...
            'focal_index',focal_index,'focus_m',focal_points_m(focal_index,:));
        case_names = ["GT" "NN" "Water"];
        if update_existing
            saved = load(result_files(sample_index,focal_index),'job');
            job = saved.job;
            assert(isequal(string(job.metrics.case_name(:))',case_names), ...
                'Unexpected case order in saved job.');
            case_names(4) = "Homogeneous";
            case_indices = 4;
        else
            case_indices = 1:3;
        end
        case_count = numel(case_names);
        requested_focus_m = focal_points_m(focal_index,:);
        assert(requested_focus_m(1)>=x_m(1) && requested_focus_m(1)<=x_m(end) && ...
            requested_focus_m(2)>=y_m(1) && requested_focus_m(2)<=y_m(end),'Focus outside grid.');
        [~,focus_ix] = min(abs(x_m-requested_focus_m(1)));
        [~,focus_iy] = min(abs(y_m-requested_focus_m(2)));
        focus_m = [x_m(focus_ix),y_m(focus_iy)];
        if update_existing
            assert(isequal(job.focus_m,focus_m),'Saved focus differs from reconstructed focus.');
        end
        job.focus_m = focus_m;
        if bone(focus_ix,focus_iy) || ~inpolygon(focus_m(1),focus_m(2),positions_m(1,:),positions_m(2,:))
            assert(~update_existing,'A saved completed target is now invalid.');
            job.status = "invalid_target";
            save_job(result_files(sample_index,focal_index),job);
            fprintf('Skipping sample %d target %d: in bone or outside ring.\n',sample_id,focal_index);
            continue
        end
        fprintf('Sample %d focus: requested [%g %g], snapped [%g %g] mm\n',sample_id,requested_focus_m*1e3,focus_m*1e3);
        distance_m = sqrt(sum((snapped_positions_m-focus_m').^2,1));
        % The same conservative gates are used for GT, NN and water (not ray delays).
        arrival_windows_us = [distance_m'/c_max, distance_m'/c_min]*1e6;
        arrival_windows_us = arrival_windows_us + [-arrival_margin_us,arrival_margin_us];
        sim1_Nt = max(double(acquisition.Nt),ceil(max(arrival_windows_us(:,2))*1e-6/dt_s)+2);
        kgrid.setTime(sim1_Nt,dt_s); time_us = (0:sim1_Nt-1)*dt_s*1e6;
        %% 6. Sim1: receive all elements in GT, predicted SoS, and water
        arrival_us = NaN(acquisition.N,case_count);
        if update_existing
            arrival_us(:,1:3) = job.arrival_us;
        end
        source = struct('p0',zeros(size(ring_mask)));
        source.p0(focus_ix,focus_iy) = initial_pressure_pa;
        sim1_args = [input_args, {'Smooth',[true false false]}];
        sensor = struct('mask',ring_mask,'record',{{'p'}});
        for medium_index = case_indices
            if medium_index==1, medium = medium_gt;
            elseif medium_index==2, medium = medium_nn;
            elseif medium_index==3, medium = medium_water;
            else, medium = medium_homogeneous;
            end
            sensor_data = feval(solver,kgrid,medium,source,sensor,sim1_args{:});
            received_pressure = single(sensor_data.p(element_to_grid,:));
            for element = 1:acquisition.N
                window_indices = find(time_us>=arrival_windows_us(element,1) & ...
                    time_us<=arrival_windows_us(element,2));
                window_pressure = received_pressure(element,window_indices);
                % Use the largest positive pressure peak within the search window.
                [peak_pressure,peak_index] = max(window_pressure);
                if ~isempty(peak_index) && all(isfinite(window_pressure)) && peak_pressure>0
                    arrival_us(element,medium_index) = time_us(window_indices(peak_index));
                end
            end
        end
        clear sensor_data received_pressure
        if any(~isfinite(arrival_us(:)))
            if update_existing
                warning('Sample %d target %d has an invalid homogeneous arrival peak.',sample_id,focal_index);
                continue
            end
            job.status = "invalid_peak";
            job.arrival_us = arrival_us;
            job.arrival_windows_us = arrival_windows_us;
            save_job(result_files(sample_index,focal_index),job);
            continue
        end

        %% 7. Reciprocal delays; water reference; enough time for all pulses
        delay_s = (max(arrival_us,[],1)-arrival_us)*1e-6;
        if update_existing
            delay_s(:,1:3) = job.delay_s;
        end
        % Conservative upper bound includes source pulse and focal-region travel.
        focus_record_end_s = max(delay_s(:))+max(distance_m)/c_min+ ...
            pulse_duration_s+sqrt(2)*focal_half_width_m/c_min+focal_tail_us*1e-6;
        sim2_Nt = max(double(acquisition.Nt),ceil(focus_record_end_s/dt_s)+1);
        kgrid.setTime(sim2_Nt,dt_s);
        sim2_time_s = (0:sim2_Nt-1)*dt_s;
        roi_ix = find(abs(x_m-focus_m(1))<=focal_half_width_m);
        roi_iy = find(abs(y_m-focus_m(2))<=focal_half_width_m);
        assert(numel(roi_ix)>2 && numel(roi_iy)>2,'Focal region too small.');
        roi_mask = zeros(size(ring_mask)); roi_mask(roi_ix,roi_iy) = 1;
        sensor = struct('mask',roi_mask,'record',{{'p','p_max_all','p_min_all'}});
        envelope_maps = zeros(numel(roi_ix),numel(roi_iy),case_count);
        comparison = table();
        if update_existing
            assert(isequal(job.x_m,x_m(roi_ix)) && isequal(job.y_m,y_m(roi_iy)), ...
                'Saved focal ROI differs from reconstructed ROI.');
            envelope_maps(:,:,1:3) = job.envelope_maps;
            comparison = job.metrics(:,1:12);
        end

        for case_index = case_indices
            %% 8. Sim2: ALL focused transmissions propagate through the GT skull
            pulse_Nt = ceil((max(delay_s(:,case_index))+pulse_duration_s)/dt_s)+1;
            transmit_time_s = (0:pulse_Nt-1)*dt_s;
            element_pulses = zeros(acquisition.N,pulse_Nt,'single');
            for element = 1:acquisition.N
                element_pulses(element,:) = single(interp1(pulse_time_s,pulse, ...
                    transmit_time_s-delay_s(element,case_index),'linear',0));
            end
            source = struct('p_mask',ring_mask,'p',element_pulses(grid_to_element,:),'p_mode','additive');
            sensor_data = feval(solver,kgrid,medium_gt,source,sensor,input_args{:});
            focal_pressure = single(sensor_data.p);
            % Process each ROI trace separately to avoid a second huge complex array.
            peak_envelope = zeros(size(focal_pressure,1),1);
            for pixel = 1:size(focal_pressure,1)
                peak_envelope(pixel) = max(abs(hilbert(double(focal_pressure(pixel,:)))));
            end
            focal_envelope_map = reshape(peak_envelope,numel(roi_ix),numel(roi_iy));
            envelope_maps(:,:,case_index) = focal_envelope_map;
            [peak_pressure,peak_index] = max(focal_envelope_map(:));
            [peak_ix,peak_iy] = ind2sub(size(focal_envelope_map),peak_index);
            peak_position_m = [x_m(roi_ix(peak_ix)),y_m(roi_iy(peak_iy))];
            target_pressure = focal_envelope_map(roi_ix==focus_ix,roi_iy==focus_iy);
            width_x_m = pressure_width(x_m(roi_ix),focal_envelope_map(:,peak_iy),peak_ix);
            width_y_m = pressure_width(y_m(roi_iy),focal_envelope_map(peak_ix,:),peak_iy);
            new_row = table(sample_id,focal_index,case_names(case_index),focus_m(1),focus_m(2), ...
                target_pressure,peak_pressure,peak_position_m(1),peak_position_m(2), ...
                norm(peak_position_m-focus_m),width_x_m,width_y_m, ...
                'VariableNames',{'sample_id','focal_index','case_name','focus_x_m','focus_y_m', ...
                'target_pressure','peak_pressure','peak_x_m','peak_y_m','focal_error_m','width_x_m','width_y_m'});
            comparison = [comparison;new_row]; %#ok<AGROW>
            clear sensor_data focal_pressure
        end

        %% 9. Score the three pressure maps and commit this completed target
        comparison.subject_id = repmat(row.subject_id,case_count,1);
        comparison.target_ratio_to_GT = comparison.target_pressure/comparison.target_pressure(1);
        lobe_masks = false(size(envelope_maps));
        clipped = false(case_count,1);
        for case_index = 1:case_count
            pressure_map = envelope_maps(:,:,case_index);
            [peak,peak_pixel] = max(pressure_map(:));
            assert(isfinite(peak) && peak>0,'Invalid Sim2 envelope.');
            % Use the connected half-maximum region containing the pressure peak.
            components = bwconncomp(pressure_map>=0.5*peak,8);
            for component = 1:components.NumObjects
                pixels = components.PixelIdxList{component};
                if any(pixels==peak_pixel)
                    lobe_masks(pixels+(case_index-1)*numel(pressure_map)) = true;
                    break
                end
            end
            lobe = lobe_masks(:,:,case_index);
            clipped(case_index) = any(lobe(1,:)) || any(lobe(end,:)) || any(lobe(:,1)) || any(lobe(:,end));
            comparison.focal_area_mm2(case_index,1) = nnz(lobe)*(acquisition.dx*1000)^2;
        end
        comparison.lobe_clipped = clipped;
        comparison.focal_area_mm2(clipped) = NaN;
        comparison.focal_iou_GT = NaN(case_count,1);
        for case_index = 1:case_count
            if ~clipped(1) && ~clipped(case_index)
                intersection = lobe_masks(:,:,1) & lobe_masks(:,:,case_index);
                union_mask = lobe_masks(:,:,1) | lobe_masks(:,:,case_index);
                comparison.focal_iou_GT(case_index) = nnz(intersection)/nnz(union_mask);
            end
        end
        if update_existing
            job.metrics = [job.metrics; comparison(4,:)];
            job.homogeneous_sos_m_s = homogeneous_sos_m_s;
        else
            job.metrics = comparison;
        end
        job.envelope_maps = single(envelope_maps);
        job.x_m = x_m(roi_ix); job.y_m = y_m(roi_iy);
        job.arrival_us = arrival_us; job.delay_s = delay_s;
        save_job(result_files(sample_index,focal_index),job);
    end
end
export_focusing_tables(output_folder);
end

%% 10. Publish a target only after its MAT file has been saved completely
function save_job(filename,job)
temporary = filename + ".tmp";
save(temporary,'job','-mat');
[ok,message] = movefile(temporary,filename,'f');
assert(ok,'%s',message);
end

function width_m = pressure_width(axis_m,profile,peak_index)
axis_m = axis_m(:); profile = double(profile(:));
threshold = profile(peak_index)*10^(-6/20);
left = peak_index; right = peak_index;
while left>1 && profile(left)>=threshold, left=left-1; end
while right<numel(profile) && profile(right)>=threshold, right=right+1; end
if left==1 && profile(left)>=threshold || right==numel(profile) && profile(right)>=threshold
    width_m = NaN; return; % Unresolved: lobe reaches recorded region boundary
end
left_cross = interp1(profile(left:left+1),axis_m(left:left+1),threshold);
right_cross = interp1(profile(right-1:right),axis_m(right-1:right),threshold);
width_m = right_cross-left_cross;
end

function export_focusing_tables(output_folder)
% Collect intermediate measurements for intracranial target filtering.
files = dir(fullfile(output_folder,'jobs','sample_*_target_*.mat'));
metrics = table();
status = table();
for k = 1:numel(files)
    result = load(fullfile(files(k).folder,files(k).name),'job');
    job = result.job;
    status = [status; table(job.sample_id,job.subject_id,job.focal_index,job.status, ...
        'VariableNames',{'sample_id','subject_id','focal_index','status'})]; %#ok<AGROW>
    if job.status=="complete"
        metrics = [metrics;job.metrics]; %#ok<AGROW>
    end
end
if isempty(status), fprintf('No target files yet.\n'); return; end
writetable(status,fullfile(output_folder,'target_status.csv'));
if isempty(metrics), return; end
writetable(metrics,fullfile(output_folder,'focusing_metrics.csv'));

end
