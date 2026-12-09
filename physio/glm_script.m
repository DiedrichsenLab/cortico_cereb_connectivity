clc; clear; close all;

% set dirs
workDir='/cifs/diedrichsen/data';
base_dir = '/cifs/diedrichsen/data/Cerebellum/Social/data';
suit_dir = fullfile(base_dir, 'suit/anatomicals');
reliab_dir = fullfile(base_dir, 'GLM_physio/reliability_maps');
anat_dir = fullfile(base_dir, 'anatomicals');

addpath(genpath('/cifs/diedrichsen/matlab'));
addpath(genpath('/home/UWO/ashahb7/Github/cortico_cereb_connectivity/cortico_cereb_connectivity/physio'))

% get subjects
excluded_subj = ["sub-03"; "sub-04"; "sub-10"; "sub-14"; "sub-24"; "sub-26"];
subj_name = getSubj(workDir, excluded_subj);

%% run GLM
social_physio_imana('t-contrast', subj_name, true, false, false, true)

%% align to SUIT
models = ["task1_retro0_hr0", "task1_retro1_hr0"];
for m=1:2
    model = models(m);
    for sn=1:length(subj_name)
        sub_id = subj_name{sn};
    
        % Input files
        def_field = fullfile(suit_dir, sub_id, 'y_anatomical_suitdef.nii');
        input_nii = fullfile(reliab_dir, sprintf('%s_glm_%s_reliability.nii', sub_id, model));

        % Setup job
        clear matlabbatch
        matlabbatch{1}.spm.spatial.normalise.write.subj.def = {def_field};
        matlabbatch{1}.spm.spatial.normalise.write.subj.resample = {input_nii};
        matlabbatch{1}.spm.spatial.normalise.write.woptions.bb   = [-78 -112 -70; 78 76 85]; % SUIT bounding box
        matlabbatch{1}.spm.spatial.normalise.write.woptions.vox  = [2 2 2]; % voxel size in mm
        matlabbatch{1}.spm.spatial.normalise.write.woptions.interp = 1; % trilinear
        matlabbatch{1}.spm.spatial.normalise.write.woptions.prefix = 'w';
        
        % Run job
        spm_jobman('run', matlabbatch);
    end
end

%% align to MNI
for sn=1:length(subj_name)
    sub_id = subj_name{sn};

    % Input files
    def_field = fullfile(anat_dir, sub_id, 'y_anatomical.nii');
    nii_dir = fullfile(base_dir, 'GLM_physio', 'glm_task0_retro1_hr0', sub_id);
    input_nii = fullfile(nii_dir, 'ess_0001.nii');

    matlabbatch{1}.spm.util.defs.comp{1}.def = {def_field};
    matlabbatch{1}.spm.util.defs.out{1}.pull.fnames = {input_nii};
    matlabbatch{1}.spm.util.defs.out{1}.pull.savedir.saveusr = {nii_dir};
    matlabbatch{1}.spm.util.defs.out{1}.pull.interp = 4; % 4 = 4th degree B-spline
    matlabbatch{1}.spm.util.defs.out{1}.pull.mask = 1;
    matlabbatch{1}.spm.util.defs.out{1}.pull.fwhm = [0 0 0];
    
    spm_jobman('run', matlabbatch);
end

%% Functions
function subj_name = getSubj(workDir, excluded_subj)
    pinfo = readtable(sprintf('%s/FunctionalFusion_new/Social/participants.tsv', workDir), ...
                      'FileType','text','Delimiter','\t','VariableNamingRule','preserve');
    subj_name = pinfo.participant_id(pinfo.exclude==0 & pinfo.pilot==0);
    subj_name = subj_name(~ismember(subj_name, excluded_subj));
end