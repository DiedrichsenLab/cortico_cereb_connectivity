"""
Train, average, fuse, and evaluate cortico-cerebellar connectivity models.

Models are stored under ``gl.conn_dir/<cerebellum>/train`` and evaluation
summaries under ``gl.conn_dir/<cerebellum>/eval``. The switches at the
bottom select the analyses to run when this file is executed.

Author: Ali Shahbazi
"""
import os
import numpy as np
import pandas as pd
from collections import defaultdict
import Functional_Fusion.dataset as fdata # from functional fusion module
import Functional_Fusion.atlas_map as at
import nitools as nt
import cortico_cereb_connectivity.globals as gl
import cortico_cereb_connectivity.run_model as rm
import cortico_cereb_connectivity.cio as cio
import cortico_cereb_connectivity.model as c_model
import cortico_cereb_connectivity.evaluation as ev

def train_models(logalpha_list = [0, 2, 4, 6, 8, 10, 12],
                 crossed = "half",
                 type = "CondHalf",
                 train_ses = 'all',
                 cond_num = 'all',
                 dataset = "MDTB",
                 add_rest = True,
                 parcellation = "Icosahedron1002",
                 subj_list = "all",
                 cerebellum='MNISymC3',
                 method = "L2reg",
                 validate_model = False,
                 std_cortex = None,
                 std_cerebellum = 'global',
                 cortical_cerebellar_act = 'ind',
                 save_path=None,
                 mname=None):
   """Fit and save subject-level or group models for one dataset.

   Args:
      logalpha_list: Log regularization values. ``None`` uses the estimator default.
      crossed: Cross-validation mode, such as ``'half'`` or ``None``.
      type: Functional Fusion data type, such as ``'CondHalf'``.
      train_ses: Training session or ``'all'``.
      cond_num: Condition selection passed to the training configuration.
      dataset: Training dataset name.
      add_rest: Include an explicit rest condition.
      parcellation: Cortical parcellation name.
      subj_list: Subject IDs, indices, a subject count, or ``'all'``.
      cerebellum: Cerebellar atlas name.
      method: Estimator class name from ``model.py``.
      validate_model: Legacy argument, currently unused.
      std_cortex: Standardization mode. By default, uses global for Somatotopic
         and WMFS and parcel-wise for other datasets.
      std_cerebellum: Cerebellar standardization mode, or ``None`` to skip it.
      cortical_cerebellar_act: Activity used to fit models, ``'ind'``, ``'avg'``, or ``'loo'``.
      save_path: Optional output directory for trained models and the training TSV.
      mname: Optional base name for the saved models.

   Returns:
      pandas.DataFrame: Training metrics and metadata for each fit.
   """


   if std_cortex is None:
      std_cortex = 'global' if dataset=='Somatotopic' or dataset=='WMFS' else 'parcel'

   config = rm.get_train_config(log_alpha=logalpha_list,
                                 crossed=crossed,
                                 type=type,
                                 cond_num=cond_num,
                                 subj_list=subj_list,
                                 cerebellum=cerebellum,
                                 parcellation=parcellation,
                                 train_dataset=dataset,
                                 method=method,
                                 train_ses=train_ses,
                                 add_rest=add_rest,
                                 std_cortex=std_cortex,
                                 std_cerebellum=std_cerebellum,
                                 cortical_cerebellar_act=cortical_cerebellar_act,
                                 append=False)
   
   # get the subject list
   config["subj_list"] = rm.get_subj_list(subj_list, dataset)

   _, _, df_tmp = rm.train_model(config, save_path=save_path, mname=mname)
   return df_tmp


def avrg_model(logalpha_list = [0, 2, 4, 6, 8, 10, 12],
               train_data = "MDTB",
               train_ses= "all",
               train_run='all',
               parcellation = 'Icosahedron1002',
               method='L2reg',
               type='CondHalf',
               cerebellum='MNISymC3',
               parameters=['coef_'],
               avrg_mode = 'avrg_sep',
               avg_id = 'avg',
               model_path=None,
               mname_base=None):
   """Average saved subject models and write a model for each regularization value.

   Args:
      logalpha_list: Log regularization values. ``None`` matches an unsuffixed fit.
      train_data: Training dataset name.
      train_ses: Session label in the saved model names.
      train_run: Legacy argument, currently unused.
      parcellation: Cortical parcellation name.
      method: Estimator class name from ``model.py``.
      type: Legacy argument, currently unused.
      cerebellum: Cerebellar atlas name.
      parameters: Fitted attributes to average, usually ``['coef_']``.
      avrg_mode: Averaging mode passed to ``run_model.calc_avrg_model``.
      avg_id: Suffix for the saved model, usually ``'avg'``.
      model_path: Optional output directory. Inputs come from the standard training directory.
      mname_base: Optional override for the training directory and model base name.
   """


   if mname_base is None:
      mname_base = f"{train_data}_{train_ses}_{parcellation}_{method}"
   if model_path is None:
      model_path = gl.conn_dir + f"/{cerebellum}/train/{mname_base}/"
   for la in logalpha_list:
      if la is not None:
         mname_ext = f"_A{la}"
      else:
         mname_ext = ""

      avrg_model,info = rm.calc_avrg_model(train_data,
                         mname_base,
                         mname_ext,
                         cerebellum=cerebellum,
                         parameters=parameters,
                         avrg_mode=avrg_mode)
      cio.save_model(avrg_model,info,model_path + f"/{mname_base}{mname_ext}_{avg_id}")


def eval_models(logalpha_list = [0, 2, 4, 6, 8, 10, 12],
                train_dataset = "MDTB",
                train_ses = "all",
                cond_num = 'all',
                method = "L2reg",
                parcellation = "Icosahedron1002",
                cerebellum='MNISymC3',
                eval_dataset = ["MDTB"],
                eval_type = ["CondHalf"],
                eval_ses  = "all",
                run = 'all',
                eval_id = 'MD_s1',
                crossed = 'half',
                add_rest = True,
                std_cortex = None,
                std_cerebellum = 'global',
                cortical_act = 'avg',
                subj_list = "all",
                model_subj_list = "all",
                model = 'avg',
                mix_param = None,
                append = False,
                dir_extra = '',
                ):
   """Evaluate saved models and write one summary TSV per evaluation dataset.

   Args:
      logalpha_list: Log regularization values. ``None`` matches an unsuffixed fit.
      train_dataset: Dataset used to train the saved models.
      train_ses: Session label in the saved model names.
      cond_num: Condition selection passed to the evaluation configuration.
      method: Estimator class name from ``model.py``.
      parcellation: Cortical parcellation name.
      cerebellum: Cerebellar atlas name.
      eval_dataset: List of datasets to evaluate.
      eval_type: Functional Fusion data type for each evaluation dataset.
      eval_ses: Evaluation session or ``'all'``.
      run: Selected run numbers or ``'all'``.
      eval_id: Suffix for the summary TSV filename.
      crossed: Cross-validation mode, such as ``'half'`` or ``None``.
      add_rest: Include an explicit rest condition.
      std_cortex: Override the cortical standardization default for each dataset.
      std_cerebellum: Cerebellar standardization mode, or ``None`` to skip it.
      cortical_act: Use individual (``'ind'``), group (``'avg'``), or
         leave-one-subject-out (``'loo'``) cortical activity.
      subj_list: Subject selection for evaluation.
      model_subj_list: Subject selection for loading subject-specific fits.
      model: Saved model suffix or subject-specific model selection.
      mix_param: Percentage of individual weights in a mixed model.
      append: Append to an existing summary TSV.
      dir_extra: Suffix for the training directory and model base name.

   Returns:
      tuple: Summary DataFrame and voxel metrics for the final evaluation dataset.
   """

   for i,ed in enumerate(eval_dataset):
      dataset_std = std_cortex
      if dataset_std is None:
         dataset_std = 'global' if ed in ('Somatotopic', 'WMFS') else 'parcel'

      eval_config = rm.get_eval_config(eval_dataset=ed,
                                       eval_ses=eval_ses,
                                       run=run,
                                       cond_num=cond_num,
                                       parcellation=parcellation,
                                       crossed=crossed, # "half", # or None
                                       type=eval_type[i],
                                       cerebellum=cerebellum,
                                       splitby=None,
                                       add_rest=add_rest,
                                       std_cortex=dataset_std,
                                       std_cerebellum=std_cerebellum,
                                       subj_list=subj_list,
                                       cortical_act=cortical_act)
      
      model_config = rm.get_model_config(dataset=train_dataset,
                                         subj_list=model_subj_list,
                                         model=model,
                                         cerebellum=cerebellum,
                                         mix_param=mix_param)

      dirname=[]
      mname=[]
      for a in logalpha_list:
         dirname.append(f"{train_dataset}_{train_ses}_{eval_config['parcellation']}_{method}{dir_extra}")
         if a is not None:
            mname.append(f"{train_dataset}_{train_ses}_{eval_config['parcellation']}_{method}{dir_extra}_A{a}")
         else:
            mname.append(f"{train_dataset}_{train_ses}_{eval_config['parcellation']}_{method}{dir_extra}")

      df, df_voxels = rm.eval_model(dirname,mname,eval_config,model_config)
      save_path = gl.conn_dir+ f"/{cerebellum}/eval"

      if not os.path.isdir(save_path):
         os.mkdir(save_path)
      else:
         pass
      ename = eval_config['eval_dataset']
      if eval_config['eval_ses'] != 'all':
         ses_code = eval_config['eval_ses'].split('-')[1]
         ename = eval_config['eval_dataset'] + ses_code
      file_name = save_path + f"/{ename}_{method}_{eval_id}.tsv"
      if os.path.isfile(file_name) & append:
         dd = pd.read_csv(file_name, sep='\t')
         df = pd.concat([dd, df], ignore_index=True)
      df.to_csv(file_name, index = False, sep='\t')
   return df,df_voxels


def eval_region_models(ext_list = [0, 2, 4, 6, 8, 10, 12],
                       train_dataset = "MDTB",
                       train_ses = "all",
                       train_run = 'all',
                       method = "L2reghalf",
                       parcellation = "Icosahedron1002",
                       cerebellum='MNISymC3',
                       eval_dataset = ["MDTB"],
                       eval_type = ["CondHalf"],
                       eval_ses  = "all",
                       eval_run='all',
                       eval_id = 'region',
                       crossed = 'half',
                       add_rest = True,
                       std_cortex = None,
                       std_cerebellum = 'global',
                       subj_list = "all",
                       model_subj_list = "all",
                       model = 'avg-half',
                       mix_param = [],
                       append = False):
   """Evaluate models separately in the 32 Nettekoven Sym32 cerebellar regions.

   Args:
      ext_list: Log regularization values used in the saved model names.
      train_dataset: Dataset used to train the models.
      train_ses: Session label in the saved model names.
      train_run: Legacy argument, currently unused.
      method: Estimator class name from ``model.py``.
      parcellation: Cortical parcellation name.
      cerebellum: Cerebellar atlas name.
      eval_dataset: List of datasets to evaluate.
      eval_type: Functional Fusion data type for each evaluation dataset.
      eval_ses: Evaluation session or ``'all'``.
      eval_run: Selected run numbers or ``'all'``.
      eval_id: Suffix for the summary TSV filename.
      crossed: Cross-validation mode, such as ``'half'`` or ``None``.
      add_rest: Include an explicit rest condition.
      std_cortex: Override the cortical standardization default for each dataset.
      std_cerebellum: Cerebellar standardization mode, or ``None`` to skip it.
      subj_list: Requested evaluation subjects. The current loop uses all participants.
      model_subj_list: Requested subject selection for loading subject-specific fits.
      model: Select ``'avg-half'`` or leave-one-subject-out (``'loo'``) models.
      mix_param: Legacy argument for mixing weights.
      append: Append to an existing regional summary TSV.
   """

   for i,ed in enumerate(eval_dataset):

      dataset_std = std_cortex
      if dataset_std is None:
         dataset_std = 'global' if ed in ('Somatotopic', 'WMFS') else 'parcel'

      config = rm.get_eval_config(train_dataset=train_dataset,
                                 eval_dataset=ed,
                                 eval_ses=eval_ses,
                                 eval_run=eval_run,
                                 parcellation=parcellation,
                                 crossed=crossed, # "half", # or None
                                 type=eval_type[i],
                                 cerebellum=cerebellum,
                                 splitby=None,
                                 add_rest=add_rest,
                                 std_cortex=dataset_std,
                                 std_cerebellum=std_cerebellum,
                                 subj_list=subj_list,
                                 model_subj_list=model_subj_list,
                                 model=model,
                                 mix_param=mix_param)
      
      config["subj_list"] = fdata.get_dataset_class(gl.base_dir, dataset=config["eval_dataset"]).get_participants().participant_id

      dirname=[]
      mname=[]
      for a in ext_list:
         dirname.append(f"{train_dataset}_{train_ses}_{config['parcellation']}_{method}")
         mname.append(f"{train_dataset}_{train_ses}_{config['parcellation']}_{method}_A{a}")

      # initialize eval dictionary
      eval_df = pd.DataFrame()
      eval_voxels = defaultdict(list)
      conn_model_list = []
      conn_info_list = []

      if config['model'] == 'avg-half':
         for d,m in zip(dirname,mname):
            model_path = os.path.join(gl.conn_dir,config['cerebellum'],'train',d)
            fname = model_path + f"/{m}_{config['model']}"
            mo,inf = cio.load_model(fname)
            conn_model_list.append(mo)
            conn_info_list.append(inf)
      elif config['model'] == 'loo':
         conn_model_list, conn_info_list = rm.get_fitted_models(dirname,mname,config)
      
      # loop over subjects
      for i, sub in enumerate(config["subj_list"]):
         print(f'- Evaluate {sub}')

         YY, info, _ = fdata.get_dataset(gl.base_dir,
                                       config["eval_dataset"],
                                       atlas=config["cerebellum"],
                                       sess=config["eval_ses"],
                                       type=config["type"],
                                       subj=str(sub))
         XX, info, _ = fdata.get_dataset(gl.base_dir,
                                       config["eval_dataset"],
                                       atlas=config["cortex"],
                                       sess=config["eval_ses"],
                                       type=config["type"],
                                       subj=str(sub))
         # Average the cortical data over parcels
         X_atlas, _ = at.get_atlas(config['cortex'],gl.atlas_dir)
         # get the vector containing tessel labels
         X_atlas.get_parcel(config['label_img'], unite_struct = False)
         # get the mean across tessels for cortical data
         XX, labels = fdata.agg_parcels(XX, X_atlas.label_vector,fcn=np.nanmean)

         # Remove Nans
         Y = np.nan_to_num(YY[0,:,:])
         X = np.nan_to_num(XX[0,:,:])

         # Add explicit rest to sessions
         if config["add_rest"]:
            Y,_ = rm.add_rest(Y,info)
            X,info = rm.add_rest(X,info)

         # eval only on some runs?
         if config["eval_run"]!='all':
            if isinstance(config["eval_run"], list):
               run_mask = info['run'].isin(config["eval_run"])
               Y = Y[run_mask.values, :]
               X = X[run_mask.values, :]
               info = info[run_mask]

         #Definitely subtract intercept across all conditions
         X = (X - X.mean(axis=0))
         Y = (Y - Y.mean(axis=0))

         if 'std_cortex' in config.keys():
            X = rm.std_data(X,config['std_cortex'])
         if 'std_cerebellum' in config.keys():
            Y = rm.std_data(Y,config['std_cerebellum'])

         # cross the halves within each session
         if config["crossed"] is not None:
            Y = rm.cross_data(Y,info,config["crossed"])

         # Get the atlas for the cerebellum
         atlas, _ = at.get_atlas(config["cerebellum"])
         atlas_dir = '/cifs/diedrichsen/data/FunctionalFusion/Atlases/tpl-MNI152NLin2009cSymC'
         atlas_fname = 'atl-NettekovenSym32_space-MNI152NLin2009cSymC_probseg.nii'
         U = atlas.read_data(f'{atlas_dir}/{atlas_fname}')
         U = U.T
         atlas_labels = np.argmax(U, axis=1)+1
         _, _, atlas_names = nt.read_lut(f'{atlas_dir}/atl-NettekovenSym32.lut')
         
         # Loop over models
         for conn_mo, conn_info in zip(conn_model_list, conn_info_list):
            for r in range(32):
               # Use subject-specific model? (indiv or loo or mix)
               if (isinstance(conn_mo,list)):
                  fitM = conn_mo[i]
               else:
                  fitM = conn_mo

               if (isinstance(conn_info,list)):
                  ti = conn_info[i]
               else:
                  ti = conn_info

               # make a subset of Y based on regions
               Y_region = Y[:, atlas_labels == r+1]
               # make a subset of W based on regions
               W_region = fitM.coef_[atlas_labels == r+1, :]

               Y_pred = X @ W_region.T

               eval_sub = {"eval_subj": sub, "num_regions": X.shape[1], "cereb_region_num": r+1,
                           "cereb_region_name": atlas_names[r+1]}

               # Copy over all scalars or strings to eval_all dataframe:
               for key, value in ti.items():
                  if not isinstance(value,(list,pd.Series,np.ndarray)):
                     eval_sub.update({key: value})
               for key, value in config.items():
                  if not isinstance(value,(list,pd.Series,np.ndarray)):
                     eval_sub.update({key: value})

               # add evaluation (summary)
               evals = rm.eval_metrics(Y=Y_region, Y_pred=Y_pred, info = info)

               # add evaluation (voxels)
               for k, v in evals.items():
                  if "vox" in k:
                     eval_voxels[k].append(v)
                  else:
                     eval_sub[k]=v

               # don't save voxel data to summary
               eval_df = pd.concat([eval_df,pd.DataFrame(eval_sub,index=[0])],ignore_index= True)


      save_path = gl.conn_dir+ f"/{cerebellum}/eval"

      if not os.path.isdir(save_path):
         os.mkdir(save_path)
      else:
         pass
      ename = config['eval_dataset']
      if config['eval_ses'] != 'all':
         ses_code = config['eval_ses'].split('-')[1]
         ename = config['eval_dataset'] + ses_code
      file_name = save_path + f"/{ename}_{method}_{eval_id}.tsv"
      if os.path.isfile(file_name) & append:
         dd = pd.read_csv(file_name, sep='\t')
         eval_df = pd.concat([dd, eval_df], ignore_index=True)
      eval_df.to_csv(file_name, index = False, sep='\t')


def fuse_models_loso(train_datasets=['MDTB', 'Language', 'WMFS', 'Demand', 'Somatotopic', 'Nishimoto', 'IBC'],
                    train_ses=['all', 'ses-localizer', 'all', 'all', 'all', 'all', 'all'],
                    eval_datasets=['MDTB', 'Language', 'WMFS', 'Demand', 'Somatotopic', 'Nishimoto', 'IBC'],
                    eval_ses=['all', 'ses-localizer', 'all', 'all', 'all', 'all', 'all'],
                    logalpha=[8, 8, 8, 8, 8, 10, 8],
                    weight=[1, 1, 1, 1, 1, 1, 1],
                    model='avg',
                    method='L2reghalf',   # should be L2reghalf if weight='voxel-rel'
                    parcellation='Icosahedron1002',
                    cerebellum='MNISymC3',
                    eval_id='Fus-avg'):
    
   # First load all basic dataset models
   """Evaluate fused models that hold out each evaluation subject in turn.

   Args:
      train_datasets: Datasets contributing fitted models.
      train_ses: Training session for each training dataset.
      eval_datasets: Evaluation datasets, each present in ``train_datasets``.
      eval_ses: Session for each evaluation dataset.
      logalpha: Log regularization value for each training dataset.
      weight: Per-dataset weights, ``'num_subj'`` for participant counts,
         or ``'voxel-rel'`` / ``'voxel-rel-WTA'`` for split-half reliability.
      model: Suffix of the dataset-level fits, such as ``'avg'``.
      method: Estimator class name. Voxel reliability uses ``'L2reghalf'``.
      parcellation: Cortical parcellation name.
      cerebellum: Cerebellar atlas name.
      eval_id: Suffix for the per-dataset summary TSVs.
   """

   coef_list = []
   num_subj = []
   rel_map_list = []
   loo_weights = [1] * len(train_datasets)
   for i, (la, tdata, tses) in enumerate(zip(logalpha, train_datasets, train_ses)):
      print(f'Loading avg model for {tdata} - {tses}')
      mname = f"{tdata}_{tses}_{parcellation}_{method}"
      model_path = os.path.join(gl.conn_dir,cerebellum,'train',mname)
      m = mname + f"_A{la}_{model}"
      fname = model_path + f"/{m}"
      conn_mo, info = cio.load_model(fname)
      coef_list.append(conn_mo.coef_)

      # Calculate the reliability map for the model
      if isinstance(weight, str) and 'voxel-rel' in weight and method=='L2reghalf':
         _, R_vox = ev.calculate_R(conn_mo.coef_1.T, conn_mo.coef_2.T)
         rel_map_list.append(2*R_vox / (R_vox + 1))

      T = fdata.get_dataset_class(gl.base_dir, dataset=tdata).get_participants()
      # Get the number of subjects in the dataset
      num_subj.append(len(T.participant_id))

   for i, edata in enumerate(eval_datasets):
      print(f'\n Fusing models for {edata}')
      # Next get all individual models from the evaluation dataset  
      indx = train_datasets.index(edata)
      dataset = fdata.get_dataset_class(gl.base_dir, dataset=edata)
      T = dataset.get_participants()

      mname = f"{edata}_{train_ses[indx]}_{parcellation}_{method}"
      mext = f"_A{logalpha[indx]}"
      config = rm.get_eval_config(eval_dataset=edata,
                                  eval_ses=eval_ses[i],
                                  parcellation=parcellation,
                                  crossed='half', # "half", # or None
                                  type='CondHalf',
                                  cerebellum=cerebellum,
                                  add_rest=True,
                                  std_cortex='global' if edata=='Somatotopic' or edata=='WMFS' else 'parcel',
                                  std_cerebellum='global',
                                  subj_list=list(T.participant_id),
                                  model='loo')
      
      # Get individual models for the individual dataset
      ind_models,info = rm.get_fitted_models([mname],[mext],config)
      # Get the first (and only) model
      ind_models = ind_models[0]
      info = info[0]
      
      # adjust the evaluation dataset weight with loo
      if weight == 'num_subj':
         loo_weights = num_subj.copy()
         loo_weights[indx] -= 1
         loo_weights /= np.sum(loo_weights)
         loo_weights *= len(train_datasets)
      elif isinstance(weight, list) and all(isinstance(w, int) for w in weight):
         loo_weights = weight

      # Get the model for the fused dataset
      loo_fuse_models = []
      Coef = np.stack(coef_list,axis=0)
      rel_map = np.stack(rel_map_list, axis=0) if rel_map_list else None
      for s,m in enumerate(ind_models):
         print('Fuse model for subject',T.participant_id.iloc[s])
         Coef_dup = Coef.copy()
         if rel_map is not None:
            rel_map_dup = rel_map.copy()
         # Find where train_data is equal to ed
         Coef_dup[indx,:,:] = m.coef_
      
         weight_norm = np.sqrt(np.nansum((Coef_dup**2),axis=(1,2),keepdims=True))
         if np.any(np.isinf(weight_norm)):
            inf_indices = np.where(np.isinf(weight_norm))[0]
            print(f"Warning: weight_norm contains inf values for dataset {train_datasets[inf_indices]}.")
         wCoef = Coef_dup/weight_norm
         wCoef = wCoef * np.array(loo_weights).reshape(-1,1,1)

         if isinstance(weight, str) and 'voxel-rel' in weight and method=='L2reghalf':
            _, R_vox = ev.calculate_R(m.coef_1.T, m.coef_2.T)
            rel_map_dup[indx,:] = 2*R_vox / (R_vox + 1)

            if 'WTA' in weight:
               # Perform winner-take-all on rel_map_dup along axis 0
               winner_mask = np.zeros_like(rel_map_dup, dtype=bool)
               winner_indices = np.argmax(rel_map_dup, axis=0)
               winner_mask[winner_indices, np.arange(rel_map_dup.shape[1])] = True
               rel_map_dup = np.where(winner_mask, 1, 0)

            wCoef = wCoef * rel_map_dup[:,:,np.newaxis]

         setattr(m,'coef_',np.nanmean(wCoef,axis=0))
         loo_fuse_models.append(m)

      # Needs to be wrapped in a list, as it is one model with a specific model per subject
      config['model'] = [loo_fuse_models]
      info['extension'] = eval_id
      info['logalpha'] = logalpha
      info['weight'] = loo_weights

      config['train_info'] = [info]
      df, df_voxels = rm.eval_model(None,None,config)
      save_path = gl.conn_dir+ f"/{cerebellum}/eval"

      ename = config['eval_dataset']
      if config['eval_ses'] != 'all':
         ses_code = config['eval_ses'].split('-')[1]
         ename = config['eval_dataset'] + ses_code
      file_name = save_path + f"/{ename}_{method}_{eval_id}.tsv"
      df['train_dataset'] = ['Fusion'] * df.shape[0]
      df['model'] = ['loo']*df.shape[0]
      df['logalpha'] = [logalpha]*df.shape[0]
      df['weight'] = [loo_weights]*df.shape[0]
      df.to_csv(file_name, index = False, sep='\t')
      

def fuse_models_lodo(train_datasets=['MDTB', 'Language', 'WMFS', 'Demand', 'Somatotopic', 'Nishimoto', 'IBC'],
                    train_ses=['all', 'ses-localizer', 'all', 'all', 'all', 'all', 'all'],
                    eval_datasets=['MDTB', 'Language', 'WMFS', 'Demand', 'Somatotopic', 'Nishimoto', 'IBC'],
                    eval_ses=['all', 'ses-localizer', 'all', 'all', 'all', 'all', 'all'],
                    add_rest=[False, False, True, True, True, False, True],
                    std_cortex=['parcel', 'parcel', 'global', 'parcel', 'global', 'parcel', 'parcel'],
                    logalpha=[8, 8, 8, 8, 8, 10, 8],
                    model='avg',
                    method='L2reghalf',
                    parcellation='Icosahedron1002',
                    cerebellum='MNISymC3',
                    cortical_act='avg',
                    eval_id='Fus-avg',
                    save_model=True):
   """Sum standardized dataset models while holding out the evaluation dataset.

   Args:
      train_datasets: Datasets contributing fitted models.
      train_ses: Training session for each training dataset.
      eval_datasets: Datasets on which to evaluate the fused models.
      eval_ses: Session for each evaluation dataset.
      add_rest: Whether to add rest for each evaluation dataset.
      std_cortex: Cortical standardization for each evaluation dataset.
      logalpha: Log regularization value for each training dataset.
      model: Use averaged subject models (``'avg'``) or group fits (``'group'``).
      method: Estimator class name from ``model.py``.
      parcellation: Cortical parcellation name.
      cerebellum: Cerebellar atlas name.
      cortical_act: Cortical activity mode, as in ``eval_models``.
      eval_id: Suffix for the combined evaluation TSV.
      save_model: Save each fused model as well as its evaluation summary.
   """

   if model not in ('avg', 'group'):
      raise ValueError("model must be 'avg' or 'group'")

   coef_list = []
   for la, tdata, tses in zip(logalpha, train_datasets, train_ses):
      print(f'Loading {model} model for {tdata} - {tses}')
      mname = f"{tdata}_{tses}_{parcellation}_{method}"
      model_path = os.path.join(gl.conn_dir,cerebellum,'train',mname)
      m = mname + f"_A{la}_{model}"
      fname = model_path + f"/{m}"
      conn_mo, info = cio.load_model(fname)
      coef_list.append(rm.std_data(conn_mo.coef_, 'global'))

   all_df = pd.DataFrame()
   for i, edata in enumerate(eval_datasets):
      print(f'\nFusing models for {edata} ...')
      subj = rm.get_subj_list('all', edata)
      eval_config = rm.get_eval_config(eval_dataset=edata,
                                  eval_ses=eval_ses[i],
                                  parcellation=parcellation,
                                  crossed='half', # "half", # or None
                                  type='CondHalf',
                                  cerebellum=cerebellum,
                                  add_rest=add_rest[i],
                                  std_cortex=std_cortex[i],
                                  std_cerebellum='global',
                                  subj_list=subj,
                                  cortical_act=cortical_act)
      
      model_config = rm.get_model_config(dataset=edata,
                                         subj_list=subj,
                                         model=model,
                                         cerebellum=cerebellum)

      # sum over the models of other datasets
      coef_to_sum = coef_list.copy()
      if edata in train_datasets:
         indx = train_datasets.index(edata)
         coef_to_sum[indx] = np.zeros_like(coef_to_sum[indx])

      fuse_model = getattr(c_model, method)()
      setattr(fuse_model,'coef_',np.nansum(coef_to_sum, axis=0))
      if save_model:
         ev_dscode = gl.dscode[gl.datasets.index(edata)]
         train_dscode = ''.join(gl.dscode).replace(ev_dscode, '')
         mname = f"{train_dscode}_{parcellation}_{method}"
         model_path = os.path.join(gl.conn_dir,cerebellum,'train',mname)
         if not os.path.isdir(model_path):
            os.mkdir(model_path)
         fname = model_path + f"/" + mname + f"_{model}"
         cio.save_model(fuse_model, info, fname)

      model_config['model'] = [fuse_model]
      info['extension'] = eval_id
      info['logalpha'] = logalpha
      model_config['train_info'] = [info]
      df, _ = rm.eval_model(None,None,eval_config, model_config)
      df['train_dataset'] = ['Fusion'] * df.shape[0]
      df['model'] = ['lodo']*df.shape[0]
      df['logalpha'] = [logalpha]*df.shape[0]

      all_df = pd.concat([all_df, df], ignore_index=True)

   save_path = gl.conn_dir+ f"/{cerebellum}/eval"
   file_name = save_path + f"/all_{method}_{eval_id}.tsv"
   all_df.to_csv(file_name, index = False, sep='\t')


def fuse_voxel_lodo(train_datasets=['MDTB', 'Language', 'WMFS', 'Demand', 'Somatotopic', 'Nishimoto', 'IBC'],
                    train_ses=['all', 'ses-localizer', 'all', 'all', 'all', 'all', 'all'],
                    eval_datasets=['MDTB', 'Language', 'WMFS', 'Demand', 'Somatotopic', 'Nishimoto', 'IBC'],
                    eval_ses=['all', 'ses-localizer', 'all', 'all', 'all', 'all', 'all'],
                    logalpha=[6, 6, 6, 2, 2, 8, 6],
                    method='L2reghalf',
                    parcellation='Icosahedron1002',
                    cerebellum='MNISymC3',
                    eval_id="Fus-lodo-voxel"):
   """Fuse split-half models using voxel-wise reliability and evaluate held-out datasets.

   Args:
      train_datasets: Datasets contributing saved ``'avg-half'`` models.
      train_ses: Training session for each training dataset.
      eval_datasets: Datasets on which to evaluate the fused models.
      eval_ses: Session for each evaluation dataset.
      logalpha: Log regularization value for each training dataset.
      method: Estimator class name. The saved fits must include split-half coefficients.
      parcellation: Cortical parcellation name.
      cerebellum: Cerebellar atlas name.
      eval_id: Suffix for the combined evaluation TSV.
   """

   coef_list = []
   rel_map_list = []
   for i, (la, tdata, tses) in enumerate(zip(logalpha, train_datasets, train_ses)):
      print(f'Loading avg-half model for {tdata} - {tses}')
      mname = f"{tdata}_{tses}_{parcellation}_{method}"
      model_path = os.path.join(gl.conn_dir,cerebellum,'train',mname)
      m = mname + f"_A{la}_avg-half"
      fname = model_path + f"/{m}"
      conn_mo, info = cio.load_model(fname)

      _, R_vox = ev.calculate_R(conn_mo.coef_1.T, conn_mo.coef_2.T)
      rel_map_list.append(2*R_vox / (R_vox + 1))
      coef_list.append((conn_mo.coef_1 + conn_mo.coef_2) / 2)
      

   all_df = pd.DataFrame()
   for i, edata in enumerate(eval_datasets):
      print(f'\nVoxel fusing models for {edata} ...')
      T = fdata.get_dataset_class(gl.base_dir, dataset=edata).get_participants()
      eval_config = rm.get_eval_config(eval_dataset=edata,
                                  eval_ses=eval_ses[i],
                                  parcellation=parcellation,
                                  crossed='half', # "half", # or None
                                  type='CondRun',
                                  cerebellum=cerebellum,
                                  add_rest=True,
                                  std_cortex='global' if edata=='Somatotopic' or edata=='WMFS' else 'parcel',
                                  std_cerebellum='global',
                                  subj_list=list(T.participant_id),
                                  cortical_act='avg')

      model_config = rm.get_model_config()
                                        
      # sum over the models of other datasets
      coef_to_sum = np.stack(coef_list, axis=0)
      rel_map_to_sum = np.stack(rel_map_list, axis=0)
      if edata in train_datasets:
         indx = train_datasets.index(edata)
         coef_to_sum[indx] = np.zeros_like(coef_to_sum[indx])     # shape: (n_datasets, n_voxels, n_regions)
         rel_map_to_sum[indx] = np.zeros_like(rel_map_to_sum[indx])

      # Normalize rel_map_to_sum columns to sum to 1
      rel_map_to_sum /= np.nansum(rel_map_to_sum, axis=0, keepdims=True)   # shape: (n_datasets, n_voxels)

      # Get the model for the fused dataset
      voxel_fuse_model = getattr(c_model, method)()
      wCoef = np.nansum(coef_to_sum * rel_map_to_sum[:, :, np.newaxis], axis=0)  # shape: (n_voxels, n_regions)
      setattr(voxel_fuse_model, 'coef_', wCoef)

      # Evaluate
      model_config['model'] = [voxel_fuse_model]
      info['extension'] = eval_id
      info['logalpha'] = logalpha
      model_config['train_info'] = [info]
      df, _ = rm.eval_model(None, None, eval_config, model_config)
      df['train_dataset'] = ['Fusion'] * df.shape[0]
      df['model'] = ['voxel-fusion']*df.shape[0]
      df['logalpha'] = [logalpha]*df.shape[0]

      all_df = pd.concat([all_df, df], ignore_index=True)

   # Save the results
   save_path = gl.conn_dir+ f"/{cerebellum}/eval"
   file_name = save_path + f"/all_{method}_{eval_id}.tsv"
   all_df.to_csv(file_name, index = False, sep='\t')


def fuse_all_models(train_datasets=['MDTB', 'Language', 'WMFS', 'Demand', 'Somatotopic', 'Nishimoto', 'IBC'],
                    train_ses=['all', 'ses-localizer', 'all', 'all', 'all', 'all', 'all'],
                    logalpha=[6, 6, 4, 4, 2, 8, 6],
                    weight=[1, 1, 1, 1, 1, 1, 1],
                    method='L2reghalf',
                    model='avg',
                    parcellation='Icosahedron1002',
                    cerebellum='MNISymC3',
                    fuse_id='Fus-all',
                    save=True):
   """Average the normalized coefficient matrices of all specified dataset models.

   Args:
      train_datasets: Datasets contributing fitted models.
      train_ses: Training session for each training dataset.
      logalpha: Log regularization value for each training dataset.
      weight: Weight for each dataset, in training order.
      method: Estimator class name from ``model.py``.
      model: Suffix of the saved dataset-level fits, such as ``'avg'``.
      parcellation: Cortical parcellation name.
      cerebellum: Cerebellar atlas name.
      fuse_id: Suffix for the fused model filename.
      save: Write the fused model and its metadata to disk.

   Returns:
      tuple: Fused model and metadata dictionary.
   """

   # Load all avg models of datasets
   coef_list = []
   for i, (la, tdata, tses) in enumerate(zip(logalpha, train_datasets, train_ses)):
      print(f'Loading avg model for {tdata} - {tses}')
      mname = f"{tdata}_{tses}_{parcellation}_{method}"
      model_path = os.path.join(gl.conn_dir,cerebellum,'train',mname)
      fname = model_path + f"/{mname}_A{la}_{model}"
      conn_mo, conn_inf = cio.load_model(fname)
      coef_list.append(conn_mo.coef_)

   # Average datasetmeans
   Coef = np.stack(coef_list,axis=0)
   weight_norm = np.sqrt(np.nansum((Coef**2),axis=(1,2),keepdims=True))
   wCoef = Coef/weight_norm
   wCoef = wCoef * np.array(weight).reshape(-1,1,1)

   fuse_model = getattr(c_model, method)()
   setattr(fuse_model, 'coef_', np.nanmean(wCoef, axis=0))

   # Make the info
   fuse_info = conn_inf.copy()
   fuse_info['train_dataset'] = f'Fusion-{model}' 
   fuse_info['extension'] = fuse_id
   fuse_info['logalpha'] = logalpha
   
   # Save the model
   if save:
      mname = f"Fusion_{parcellation}_{method}"
      model_path = os.path.join(gl.conn_dir,cerebellum,'train',mname)
      if os.path.exists(model_path) == False:
         os.makedirs(model_path)
      cio.save_model(fuse_model, fuse_info, model_path + f"/{mname}_{fuse_id}")

   return fuse_model, fuse_info


def train_global_model(train_dscode=''.join(gl.dscode),
                       method='L2reg',
                       cerebellum='MNISymC3',
                       parcellation='Icosahedron1002',
                       mname_ext=None,
                       logalpha_list=[0, 2, 4, 6, 8, 10],
                       exc_net=None,
                       hippocampus=None,
                       append=False):
   """Fit global models on combined group activity from multiple datasets.

   Args:
      train_dscode: Concatenated training dataset codes from ``globals.dscode``.
      method: Estimator class name from ``model.py``.
      cerebellum: Cerebellar atlas name.
      parcellation: Cortical parcellation name.
      mname_ext: Optional extension for the model filename.
      logalpha_list: Log regularization values. ``None`` uses the estimator default.
      exc_net: Optional Yeo network number to exclude from the training predictors.
      hippocampus: Optional hippocampal atlas to include among the predictors.
      append: Append to the existing training summary.
   """

   config = rm.get_train_config(train_dataset = train_dscode,
                                method = method,
                                log_alpha = logalpha_list,
                                parcellation=parcellation,
                                cerebellum = cerebellum,
                                hippocampus=hippocampus,
                                append=append)
   
   if exc_net is not None:
      config['exclude_network'] = exc_net

   if hippocampus is None:
      save_name = f'{train_dscode}_data'
   else:
      save_name = f'{train_dscode}+hipp_data'
   rm.train_global_model(config, mname_ext=mname_ext)#, save_data_name=save_name, load_data=True)


def eval_global_model(train_dscode=''.join(gl.dscode),
                      eval_dataset='HCPur100',
                      parcellation='Icosahedron1002',
                      cerebellum='MNISymC3',
                      method='L2reg',
                      mname_ext=None,
                      logalpha_list=[0, 2, 4, 6, 8, 10],
                      hippocampus=None,
                      append=False,
                      eval_id='MdWfIbDeNiSoScLa-global-Cavg'):
   """Evaluate saved global models using group-average cortical activity.

   Args:
      train_dscode: Concatenated dataset codes in the saved model names.
      eval_dataset: Evaluation dataset. Session, rest, and standardization are read
         from the settings for this dataset in ``globals.py``.
      parcellation: Cortical parcellation used for training and evaluation.
      cerebellum: Cerebellar atlas name.
      method: Estimator class name from ``model.py``.
      mname_ext: Optional extension in the model filename.
      logalpha_list: Log regularization values. ``None`` matches an unsuffixed fit.
      hippocampus: Optional hippocampal atlas used when fitting the model.
      append: Append to an existing evaluation TSV.
      eval_id: Suffix for the summary TSV filename.
   """
      
   indx = gl.datasets.index(eval_dataset)

   eval_config = rm.get_eval_config(eval_dataset=eval_dataset,
                                    eval_ses=gl.sessions[indx],
                                    parcellation=parcellation,
                                    add_rest=gl.add_rest[indx],
                                    std_cortex=gl.std_cortex[indx],
                                    cortical_act='avg',
                                    cerebellum=cerebellum,
                                    hippocampus=hippocampus)
   
   model_config = rm.get_model_config(dataset=train_dscode,
                                      cerebellum=cerebellum,
                                      hippocampus=hippocampus)
   
   df_all = pd.DataFrame()
   if hippocampus is not None:
      mname = f"{train_dscode}_{parcellation}-{hippocampus}_{method}"
   else:
      mname = f"{train_dscode}_{parcellation}_{method}"
   model_path = os.path.join(gl.conn_dir,cerebellum,'train',mname)
   if mname_ext is None:
      mname_plus = mname
   else:
      mname_plus = mname + f"_{mname_ext}"
   for la in logalpha_list:
      if la is not None:
         m = mname_plus + f"_A{la}_global"
      else:
         m = mname_plus + f"_global"
      fname = model_path + f"/{m}"
      conn_mo, info = cio.load_model(fname)
      model_config['model'] = [conn_mo]
      model_config['logalpha'] = la
      info['extension'] = eval_id
      model_config['train_info'] = [info]

      df, _ = rm.eval_model(None, None, eval_config, model_config)
      df['model'] = ['global']*df.shape[0]

      df_all = pd.concat([df_all, df], ignore_index=True)

   save_path = gl.conn_dir+ f"/{cerebellum}/eval"
   if not os.path.isdir(save_path):
      os.mkdir(save_path)
   else:
      pass
   ename = eval_config['eval_dataset']
   if eval_config['eval_ses'] != 'all':
      ses_code = eval_config['eval_ses'].split('-')[1]
      ename = eval_config['eval_dataset'] + ses_code
   file_name = save_path + f"/{ename}_{method}_{eval_id}.tsv"
   if os.path.isfile(file_name) & append:
      dd = pd.read_csv(file_name, sep='\t')
      df_all = pd.concat([dd, df_all], ignore_index=True)
   df_all.to_csv(file_name, index = False, sep='\t')


def eval_mix_model(train_dscode='WfIbDeNiSoScLa',
                   eval_dataset='MDTB',
                   eval_ses='all',
                   add_rest=False,
                   std_cortex='parcel',
                   std_cerebellum='global',
                   run='all',
                   parcellation='Icosahedron1002',
                   cerebellum='MNISymC3',
                   method='L2reg',
                   crossed='half',
                   eval_type='CondHalf',
                   global_logalpha=8,
                   logalpha_list=[8],
                   cond_num='rnd_eval',
                   subj_list='all',
                   cortical_act='ind',
                   eval_id='WfIbDeNiSoScLa-mix-Cind',
                   dir_extra='_CV',
                   mix_params=np.linspace(0,100,11),
                   append=False):
   """Evaluate mixtures of saved global and subject-specific model weights.

   Args:
      train_dscode: Concatenated dataset codes in the global model name.
      eval_dataset: Dataset for evaluation and the subject-specific fits.
      eval_ses: Session for evaluation and the subject-specific fits.
      add_rest: Include an explicit rest condition.
      std_cortex: Cortical standardization mode.
      std_cerebellum: Cerebellar standardization mode.
      run: Selected evaluation runs or ``'all'``.
      parcellation: Cortical parcellation name.
      cerebellum: Cerebellar atlas name.
      method: Estimator class name from ``model.py``.
      crossed: Cross-validation mode, such as ``'half'`` or ``None``.
      eval_type: Functional Fusion data type.
      global_logalpha: Log regularization value of the global model.
      logalpha_list: Log regularization values of the subject-specific models.
      cond_num: Condition selection passed to the evaluation configuration.
      subj_list: Subject selection for evaluation.
      cortical_act: Cortical activity mode, as in ``eval_models``.
      eval_id: Suffix for the summary TSV filename.
      dir_extra: Suffix for the subject-model training directory and model base name.
      mix_params: Percentages of individual model weights to evaluate.
      append: Append to an existing evaluation TSV.
   """

   # Load the fusion lodo model
   print(f'Loading Fusion global model for {train_dscode}')
   mname = f"{train_dscode}_{parcellation}_{method}"
   model_path = os.path.join(gl.conn_dir,cerebellum,'train',mname)
   fname = model_path + f"/{mname}_A{global_logalpha}_global"
   fuse_mo, _ = cio.load_model(fname)

   eval_config = rm.get_eval_config(eval_dataset=eval_dataset,
                                    eval_ses=eval_ses,
                                    run=run,
                                    cond_num=cond_num,
                                    parcellation=parcellation,
                                    crossed=crossed, # "half", # or None
                                    type=eval_type,
                                    cerebellum=cerebellum,
                                    splitby=None,
                                    add_rest=add_rest,
                                    std_cortex=std_cortex,
                                    std_cerebellum=std_cerebellum,
                                    subj_list=subj_list,
                                    cortical_act=cortical_act)
   
   dirname=[]
   mname=[]
   for a in logalpha_list:
      dirname.append(f"{eval_dataset}_{eval_ses}_{eval_config['parcellation']}_{method}{dir_extra}")
      mname.append(f"{eval_dataset}_{eval_ses}_{eval_config['parcellation']}_{method}{dir_extra}_A{a}")

   df_all = pd.DataFrame()
   for mix_p in mix_params:
      model_config = rm.get_model_config(dataset=eval_dataset,
                                       subj_list=subj_list,
                                       model='mix',
                                       cerebellum=cerebellum,
                                       mix_param=mix_p)
      model_config['mix_model'] = fuse_mo

      df, _ = rm.eval_model(dirname,mname,eval_config,model_config)
      df_all = pd.concat([df_all, df], ignore_index=True)

   save_path = gl.conn_dir+ f"/{cerebellum}/eval"
   if not os.path.isdir(save_path):
      os.mkdir(save_path)
   else:
      pass
   ename = eval_config['eval_dataset']
   if eval_config['eval_ses'] != 'all':
      ses_code = eval_config['eval_ses'].split('-')[1]
      ename = eval_config['eval_dataset'] + ses_code
   file_name = save_path + f"/{ename}_{method}_{eval_id}.tsv"
   if os.path.isfile(file_name) & append:
      dd = pd.read_csv(file_name, sep='\t')
      df_all = pd.concat([dd, df_all], ignore_index=True)
   df_all.to_csv(file_name, index = False, sep='\t')


if __name__ == "__main__":
   do_train = False
   do_eval = False
   do_region_eval = False
   do_loso_fuse = False
   do_lodo_fuse = True
   do_voxel_lodo_fuse = False
   do_fuse_all = False
   do_train_global = False
   do_eval_global = False
   do_fuse_lodo_mix = False
   method = 'NNLS'
   cereb_atlas = 'MNISymC3'
   hippocampus = None#'MNIAsymHippocampus'
   parcellation = 'Icosahedron1002'
   global_best_la = 0
   
   # models = [['avg']]
   # models = ['avg', 'loo']
   # models = ['avg']
   # models = ['loo']
   # models = ['group_loo']
   # models = ['avg-half']
   models = ['group']
   # models = ['group', 'avg']
   # models = ['mix']; mix_params = np.linspace(0,100,11)

   #  Dataset_name   (train_ses, add_rest, std_cortex, best_logalpha)
   train_types = {
      'MDTB':        ('all',                 False,   'parcel',   0),
      'Language':    ('ses-localizer',       False,   'parcel',   2),
      'Social':      ('ses-social',          False,   'parcel',   0),
      'WMFS':        ('all',                 True,    'global',   0),
      'Demand':      ('all',                 True,    'parcel',   2),
      'Somatotopic': ('all',                 True,    'global',   0),
      'Nishimoto':   ('all',                 False,   'parcel',   0),
      'IBC':         ('all',                 True,    'parcel',   0),
      'HCPur100':    ('all',                 True,    'parcel',   0),
   }

   eval_types = {
      'MDTB':        ('all',                 False,   'parcel',   models),
      'Language':    ('ses-localizer',       False,   'parcel',   models),
      'Social':      ('ses-social',          False,   'parcel',   models),
      'WMFS':        ('all',                 True,    'global',   models),
      'Demand':      ('all',                 True,    'parcel',   models),
      'Somatotopic': ('all',                 True,    'global',   models),
      'Nishimoto':   ('all',                 False,   'parcel',   models),
      'IBC':         ('all',                 True,    'parcel',   models),
      'HCPur100':    ('all',                 True,    'parcel',   models),
   }

   for train_dataset, (train_ses, add_rest, std_cortex, best_la) in train_types.items():
      if do_train:
         if models[0] == 'mix':
            cond_num = 'rnd_train'
         else:
            cond_num = 'all'

         # print(f'Train: {train_dataset} - individual')
         # train_models(dataset=train_dataset, train_ses=train_ses, add_rest=add_rest, std_cortex=std_cortex,
         #              method=method, cerebellum=cereb_atlas, parcellation=parcellation,
         #             #  mname=f"{train_dataset}_{train_ses}_{parcellation}_{method}_CV",
         #             #  subj_list=np.arange(12, 22),
         #              logalpha_list=[None])

         # print(f'Train: {train_dataset} - avg')
         # avrg_model(train_data=train_dataset, train_ses=train_ses, method=method,
         #            cerebellum=cereb_atlas, parcellation=parcellation,
         #            logalpha_list=[2])
                  #   avrg_mode='avg-half')

         print(f'Train: {train_dataset} - group')
         train_models(dataset=train_dataset, train_ses=train_ses, add_rest=add_rest, std_cortex=std_cortex,
                      method=method, cerebellum=cereb_atlas, parcellation=parcellation,
                      cortical_cerebellar_act='avg', logalpha_list=[best_la])

      for eval_dataset, (eval_ses, add_rest, std_cortex, models) in eval_types.items():
         if do_eval:
            for model in models:
               if (train_dataset == eval_dataset) & (isinstance(model, list)) & (model[0]=='avg'):
                  continue
               elif (train_dataset == eval_dataset) & ((model=='group') | (model=='avg')):
                  continue
               elif (train_dataset != eval_dataset) & (("loo" in model) | (model=='mix')):
                  continue

               print(f'Train: {train_dataset} - Eval: {eval_dataset} - {model}')
               if isinstance(model, list):
                  eval_id = train_dataset+"-"+str(model[0])
               else:
                  eval_id = train_dataset+"-"+model
               
               if model == 'ind':
                  D = fdata.get_dataset_class(gl.base_dir, train_dataset)
                  T = D.get_participants()
                  eval_id = train_dataset+"-"+model
                  model = list(T['participant_id'])
               
               if model=='mix':
                  for p in mix_params:
                     eval_models(train_dataset=train_dataset, train_ses=train_ses, eval_dataset=[eval_dataset], eval_ses=eval_ses,
                              add_rest=add_rest, std_cortex=std_cortex, model=model, method=method,
                              cortical_act='avg', eval_id=eval_id+"-CV-Cavg", logalpha_list=[best_la],
                              mix_param=p, cond_num='rnd_eval', dir_extra='_CV', append=True)
               else:
                  eval_models(train_dataset=train_dataset, train_ses=train_ses, eval_dataset=[eval_dataset], eval_ses=eval_ses,
                              add_rest=add_rest, std_cortex=std_cortex, model=model, method=method, parcellation=parcellation,
                              cortical_act='avg', eval_id=eval_id+"-Cavg",
                              logalpha_list=[0], append=True)
                              # logalpha_list=[None])#, 4, 6, 8, 10, 12])
         
         if do_region_eval:
            if train_dataset != eval_dataset:
               print(f'Eval: {train_dataset} - {eval_dataset} - region')
               eval_id = train_dataset+"-avg-region"
               eval_region_models(train_dataset=train_dataset, train_ses=train_ses, eval_dataset=[eval_dataset], eval_ses=eval_ses,
                                 add_rest=add_rest, std_cortex=std_cortex, method=method, ext_list=[best_la], eval_id=eval_id)
            else:
               print(f'Eval: {train_dataset} - {eval_dataset} - region')
               eval_id = train_dataset+"-loo-region"
               eval_region_models(train_dataset=train_dataset, train_ses=train_ses, eval_dataset=[eval_dataset], eval_ses=eval_ses,
                                 add_rest=add_rest, std_cortex=std_cortex, model='loo', method=method, ext_list=[best_la], eval_id=eval_id)
               
   if do_loso_fuse:
      for model in models:
         eval_id = "Fus06-bestSTD-voxel-WTA"# + model
         fuse_models_loso(train_datasets=list(train_types.keys()),
                         train_ses=[value[0] for value in train_types.values()],
                         eval_datasets=list(eval_types.keys()),
                         eval_ses=[value[0] for value in eval_types.values()],
                         logalpha=[value[3] for value in train_types.values()],
                        #  weight=[1]*len(train_types),
                         weight='voxel-rel-WTA',
                         model=model,
                         method=method,
                         parcellation=parcellation,
                         cerebellum=cereb_atlas,
                         eval_id=eval_id)
         
   if do_lodo_fuse:
      for model in models:
         eval_id = "Fus-lodo-" + model + "-Cavg"
         fuse_models_lodo(train_datasets=list(train_types.keys()),
                           train_ses=[value[0] for value in train_types.values()],
                           eval_datasets=list(eval_types.keys()),
                           eval_ses=[value[0] for value in eval_types.values()],
                           add_rest=[value[1] for value in eval_types.values()],
                           std_cortex=[value[2] for value in eval_types.values()],
                           logalpha=[value[3] for value in train_types.values()],
                           model=model,
                           method=method,
                           parcellation=parcellation,
                           cerebellum=cereb_atlas,
                           cortical_act='avg',
                           eval_id=eval_id,
                           save_model=True)

   if do_voxel_lodo_fuse:
      eval_id = "Fus-lodo-voxel"
      fuse_voxel_lodo(train_datasets=list(train_types.keys()),
                        train_ses=[value[0] for value in train_types.values()],
                        eval_datasets=list(eval_types.keys()),
                        eval_ses=[value[0] for value in eval_types.values()],
                        logalpha=[value[3] for value in train_types.values()],
                        method=method,
                        parcellation=parcellation,
                        cerebellum=cereb_atlas,
                        eval_id=eval_id)
      
   if do_fuse_all:
      for model in models:
         print(f'Fusing all models for {model}')
         fuse_id = f'Fus-{model}'
         fuse_all_models(train_datasets=list(train_types.keys()),
                        train_ses=[value[0] for value in train_types.values()],
                        logalpha=[value[3] for value in train_types.values()],
                        weight=[1]*len(train_types),
                        method=method,
                        model=model,
                        parcellation=parcellation,
                        cerebellum=cereb_atlas,
                        fuse_id=fuse_id)
   
   if do_train_global:
      # print(f'\nTraining global models')
      # train_dscode = gl.get_ldo_names()
            tr_ds = gl.traindata_string()
      # for tr_ds in train_dscode:
            # print(f'{tr_ds}:')
         # for net in range(1, 18):
            # print(f'{tr_ds}: no yeo{net}')
            train_global_model(train_dscode=tr_ds,
                              method=method,
                              cerebellum=cereb_atlas,
                              hippocampus=hippocampus,
                              parcellation=parcellation,
                              # mname_ext=f"no-yeo{net}",
                              # mname_ext="+hipp",
                              # exc_net=net,
                              logalpha_list=[4],
                              # logalpha_list=[None, 0, 2, 4, 6, 8, 10],
                              append=False)
            
   if do_eval_global:
      for ds in list(eval_types.keys()):
         print(f'\nEvaluating global model for {ds}')
         d = gl.datasets.index(ds)
         train_dscode = ''.join(gl.dscode[:d]+gl.dscode[d+1:])
         # if hippocampus is None:
         #    eval_id = train_dscode + f'-noyeo{}-global-Cavg'
         #    # eval_id = train_dscode + '-sc-global-Cavg'
         # else:
         #    eval_id = train_dscode + '+hipp-global-Cavg'
         for net in range(1, 18):
            eval_id = train_dscode + f'-noyeo{net}-global-Cavg'
            eval_global_model(train_dscode=train_dscode,
                              eval_dataset=ds,
                              cerebellum=cereb_atlas,
                              hippocampus=hippocampus,
                              parcellation=parcellation,
                              method=method,
                              mname_ext=f"no-yeo{net}",
                              logalpha_list=[4],
                              # logalpha_list=[None, 0, 2, 4, 6, 8, 10],
                              eval_id=eval_id)
               
   if do_fuse_lodo_mix:
      for i, (ds, (eval_ses, add_rest, std_cortex, la)) in enumerate(train_types.items()):
         print(f'Mixing Fusion model with {ds}')
         d = gl.datasets.index(ds)
         train_dscode = ''.join(gl.dscode[:d]+gl.dscode[d+1:]).replace('Ht', '')
         eval_id = train_dscode + '-mix-Cind'
         eval_mix_model(train_dscode=train_dscode,
                        eval_dataset=ds,
                        eval_ses=eval_ses,
                        add_rest=add_rest,
                        std_cortex=std_cortex,
                        cerebellum=cereb_atlas,
                        method=method,
                        global_logalpha=global_best_la,
                        logalpha_list=[la],
                        cond_num='rnd_eval',
                        cortical_act='ind',
                        dir_extra='_CV',
                        mix_params=mix_params,
                        eval_id=eval_id)
         
