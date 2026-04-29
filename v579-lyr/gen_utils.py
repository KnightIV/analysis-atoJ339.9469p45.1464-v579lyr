import os
import gzip
import shutil

import phoebe
from phoebe import u

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from matplotlib.animation import FuncAnimation
from IPython import display
import ipywidgets

ITURBIDE_PLOT_COLORS = {'lcIturbide@dataset': 'black', 'lcIturbide@model': 'r'}

def display_anims(rows: int, cols: int, *anims: FuncAnimation):
	plt.rcParams["animation.html"] = "html5"
	plt.rcParams["figure.figsize"] = (15,8)
	
	grid = ipywidgets.GridspecLayout(n_rows=rows, n_columns=cols)
	for row in range(rows):
		for col in range(cols):
			index = (row*cols) + col
			anim = anims[index]
			grid[row, col] = ipywidgets.HTML(anim.to_html5_video())

	display.display(grid)

def display_anim(anim: FuncAnimation):
	originalBackend = plt.rcParams['backend']
	plt.rcParams['backend'] = 'Agg'
	display.display(display.HTML(anim.to_html5_video()))
	plt.rcParams['backend'] = originalBackend

def __match_any_twig(twig: str, twigs_list: list[str]) -> str:
	for refTwig in twigs_list:
		refComponents = refTwig.split('@')
		twigComponents = twig.split('@')

		if len(set(refComponents) & set(twigComponents)) != 0:
			return refTwig
		
	return None

def print_fitted_vals(b: phoebe.Bundle, solution: str, adopt_twigs: list[str] = None, units: dict[str, u.Unit] = {}):
	for twig, value, unit in zip(b.get_value('fitted_twigs', solution=solution),
								b.get_value('fitted_values', solution=solution),
								b.get_value('fitted_units', solution=solution)):
		refTwig = __match_any_twig(twig, adopt_twigs) if adopt_twigs is not None else None
		unitTwig = __match_any_twig(twig, list(units.keys()))
		try:
			originalUnit = u.Unit(unit)
			quantity = value * originalUnit
			print(twig, f"{quantity.to(units.get(unitTwig, originalUnit)).value:.5f}", 
		 					units.get(unitTwig, originalUnit).to_string(), 
		 					"(Not adopting)" if adopt_twigs is not None and refTwig is None else "")
		except:
			print(twig, value, unit)

def print_fitted_twigs_constraints(b: phoebe.Bundle, solution: str, units: dict[str, u.Unit] = {}, adopt_twigs: list[str] = None):
	for fitTwig in b.get_value('fitted_twigs', solution=solution):
		refTwig = __match_any_twig(fitTwig, adopt_twigs) if adopt_twigs is not None else None
		unitTwig = __match_any_twig(fitTwig, list(units.keys()))
		quantity = b.get_quantity(fitTwig)
		try:
			print("C" if b[fitTwig].constrained_by else " ",
					fitTwig,
					f"{quantity.to(units.get(unitTwig, quantity.unit)):.5f}",
					"(Not adopting)" if adopt_twigs is not None and refTwig is None else "")
		except:
			print("C" if b[fitTwig].constrained_by else " ",
				  fitTwig,
				  quantity,
				  "(Not adopting)" if adopt_twigs is not None and refTwig is None else "")

def save_bundle(b: phoebe.Bundle, bundle_name: str, subfolder: str = None, overwrite: bool = True, compress: bool = True) -> str:
	if not os.path.exists("bundle-saves"):
		os.mkdir("bundle-saves")

	saveFolder = "bundle-saves"
	if subfolder:
		saveFolder = f"bundle-saves/{subfolder}"
		os.makedirs(saveFolder, exist_ok=True)

	if os.path.exists(os.path.join(saveFolder, bundle_name)):
		if overwrite:
			print(f"CAUTION: overwriting {os.path.join(saveFolder, bundle_name)}")
		else:
			print(f"NOT OVERWRITING: {os.path.join(saveFolder, bundle_name)} bundle already exists.")
			return
	
	jsonFile = b.save(f"{saveFolder}/{bundle_name}.json")
	if compress:
		with open(jsonFile, 'rb') as f_in:
			with gzip.open(f"{jsonFile}.gz", 'wb') as f_out:
				shutil.copyfileobj(f_in, f_out)
		os.remove(jsonFile)
		return f"{jsonFile}.gz"
	
	return jsonFile

def load_bundle(bundle_name: str, subfolder: str = None, parent_folder: str = "") -> phoebe.Bundle:
	saveFolder = "bundle-saves"
	if parent_folder:
		saveFolder = f"{parent_folder}/bundle-saves"
	if subfolder:
		saveFolder = f"{saveFolder}/{subfolder}"

	tempJsonFile = f"{saveFolder}/{bundle_name}.json"
	with gzip.open(f"{saveFolder}/{bundle_name}.json.gz", 'rb') as f_in:
		with open(tempJsonFile, 'wb') as f_out:
			shutil.copyfileobj(f_in, f_out)
	
	b = phoebe.load(tempJsonFile)
	os.remove(tempJsonFile)
	return b

def avoid_atmosphere_errors(b: phoebe.Bundle):
	b.set_value_all(qualifier='ld_mode', value='manual') # original value = interp
	b.set_value_all(qualifier='ld_mode_bol', value='manual') # original value = lookup
	b.set_value_all(qualifier='atm', value='blackbody') # original value = ck2004

def reset_atmosphere(b: phoebe.Bundle):
	b.set_value_all(qualifier='ld_mode', value='interp') # original value = interp
	b.set_value_all(qualifier='ld_mode_bol', value='lookup') # original value = lookup
	b.set_value_all(qualifier='atm', value='ck2004')  # original value = ck2004

def gen_animated_mesh(b: phoebe.Bundle, logger=None, meshDataset="mesh01", fc='teffs', **plot_kwargs):
	if logger: logger.setLevel('ERROR')
	default_kwargs = {
		"draw_sidebars": True,
		"color": "inferno"
	}

	_, mplfig = b.plot(dataset=meshDataset, kind='mesh', fc=fc, ec='face', animate=True, **(default_kwargs | plot_kwargs))
	if logger: logger.setLevel('WARNING')
	return mplfig

def animate_mesh(b: phoebe.Bundle, logger=None, meshDataset="mesh01", fc='teffs', **plot_kwargs):
	display_anim(gen_animated_mesh(b, logger, meshDataset, fc, **plot_kwargs))

def get_enabled_datasets(b: phoebe.Bundle):
	enabledDatasets = []
	for c in b.computes:
		for d in b.datasets:
			if b.get_value(qualifier='enabled', compute=c, dataset=d) and d not in enabledDatasets:
				enabledDatasets.append(d)
	return enabledDatasets

def abilitate_datasets(b: phoebe.Bundle, enable_datasets: list[str], include_mesh: bool = True):
	"""
	Enables specified datasets and disables all others.
	"""
	enable_datasets = enable_datasets.copy()
	if include_mesh:
		enable_datasets.append('mesh01')
		
	for d in b.datasets:
		if d in enable_datasets:
			b.enable_dataset(d)
		else:
			b.disable_dataset(d)
		# b.set_value_all(qualifier='enabled', dataset=d, value=(d in localDatasets))

def abilitate_features(b: phoebe.Bundle, *enable_features: list[str]):
	"""
	Enables specified features (eg. spots) and disables all others.
	"""		
	for d in b.features:
		if d in enable_features:
			b.enable_feature(d)
		else:
			b.disable_feature(d)

def plot_model_residuals_figsize(b: phoebe.Bundle, figsize: tuple[float, float], model: str, dataset_groups: list[list[str] | str] = None, phase=True, scale_max_flux=True,
							  model_kwargs: dict['str', 'str'] = {}, residuals_kwargs: dict['str', 'str'] = {}, **plot_kwargs) -> None:
    """
    Plots specified model for the datasets given. Plots dataset(s) with model overlay alongside residuals side-by-side.
    """
    defaultPlotKwargs = {
        'marker': {'dataset': '.'},
        # 'color': GAIA_PLOT_COLORS | ZTF_PLOT_COLORS | ZTF_TRIMMED_PLOT_COLORS | ITURBIDE_PLOT_COLORS,
        'color': ITURBIDE_PLOT_COLORS,
        'legend': True,
        'ls': {'model': 'solid'}
    }
    for key, defaultVal in defaultPlotKwargs.items():
        plot_kwargs[key] = plot_kwargs.get(key, defaultVal)

    if dataset_groups is None:
        dataset_groups = b.filter(kind='lc').datasets
	
    if type(dataset_groups[0]) is str:
        scale_max_flux = False

    residuals_kwargs['marker'] = '.'

    for datasets in dataset_groups:
        maxFlux = 0
        if scale_max_flux:
            for d in datasets:
                maxFlux = max([maxFlux, max(b.get_value(qualifier='fluxes', context='dataset', dataset=d))])
            maxFluxScale = 1 + 0.17*(len(datasets))

        fig = plt.figure(figsize=figsize)
        b.plot(x=('phase' if phase else 'times'), model=model, dataset=datasets, axorder=1, fig=fig, s={'dataset':0.008, 'model': 0.015}, ylim=(None, maxFluxScale*maxFlux if scale_max_flux else None), **(plot_kwargs | model_kwargs))
        b.plot(x=('phase' if phase else 'times'), y='residuals', model=model, dataset=datasets, axorder=2, fig=fig, subplot_grid=(1,2), s=0.008, show=True, **(plot_kwargs | residuals_kwargs))

def export_compute(b: phoebe.Bundle, model: str, datasets: list[str], subfolder: str = None, **compute_kwargs) -> None:
	if not os.path.exists("external-compute"):
		os.mkdir("external-compute")

	computeFolder = "external-compute"
	if subfolder:
		computeFolder = f"external-compute/{subfolder}"
		os.makedirs(computeFolder, exist_ok=True)

	b.export_compute(script_fname=os.path.join(computeFolder, f"{model}.py"), out_fname=f"./results/{model}.model", 
				  model=model, dataset=datasets, **compute_kwargs)
	
def adopt_solution(b: phoebe.Bundle, solution_name:str=None, model_name: str = None,
					reset_params=False, solution_file:str=None, 
					run_compute=True, print_sol=True, compute='phoebe01',
				   	avoid_nans=True, adopt_solution_kwargs: dict[str, str] = {}, **compute_kwargs) -> None:
	if solution_file:
		solution_name = b.import_solution(solution_file, solution=solution_name, overwrite=True).solutions[0]

	if print_sol:
		print("Adopted:")
		print_fitted_vals(b, solution_name)
		print("\nOriginal values:")
		print_fitted_twigs_constraints(b, solution_name)

	try:
		initValues = {}
		if reset_params:
			for twig in b.get_value(qualifier='fitted_twigs', solution=solution_name):
				initValues[twig] = b.get_quantity(twig)

		if 'adopt_twigs' not in adopt_solution_kwargs:
			adopt_twigs = b.get_value('fitted_twigs', solution=solution_name)
			if avoid_nans:
				for t, val in zip(adopt_twigs, b.get_value('fitted_values', solution=solution_name)):
					if not val:
						adopt_twigs.remove(t)
			adopt_solution_kwargs['adopt_twigs'] = adopt_twigs

		b.adopt_solution(solution_name, **adopt_solution_kwargs)

		if run_compute: 
			b.run_compute(model=model_name, compute=compute, **compute_kwargs, overwrite=True)
	except Exception as e:
		raise e
	finally:
		if reset_params:
			for twig, val in initValues.items():
				b.set_value(twig, value=val)


def print_chi2(b: phoebe.Bundle, model: str, normalize=False):
	"""
	Prints the chi2 fit of a model for all available datasets: Iturbide, Aviles, Gaia, and ZTF data, both normalized
	and raw datasets. Silently ignores any dataset that isn't present in the specified model.
	"""

	rawGaiaDatasets = [d for d in b.datasets if ('raw' in d and 'gaia' in d) or ('Gaia' in d)]
	ztfDatasets = [d for d in b.datasets if 'Ztf' in d]
	allLcs = [d for d in b.datasets if 'mesh' not in d]
	
	print(f"{model} - {b.calculate_chi2(model=model, dataset=allLcs)}", "=================================================", sep='\n')

	try:
		print('\t', "Gaia (Raw) -", np.sum(b.calculate_chi2(model=model, dataset=rawGaiaDatasets)))
		for gd in rawGaiaDatasets:
			print('\t\t', gd, "-", np.sum(b.calculate_chi2(model=model, dataset=gd)))
		print("------------------------------------------------")
	except: pass

	try:
		numObservations = len(b.get_value(qualifier='times', dataset='lcIturbide', context='dataset'))
		chi2 = b.calculate_chi2(model=model, dataset='lcIturbide')
		if normalize:
			chi2 /= numObservations
		print('\t', "Iturbide (Norm) -", chi2)
	except: pass

	print("------------------------------------------------")

	try:
		numObservations = len(b.get_value(qualifier='times', dataset='lcTess', context='dataset'))
		chi2 = b.calculate_chi2(model=model, dataset='lcTess')
		if normalize:
			chi2 /= numObservations
		print('\t', "TESS -", chi2)
	except: pass

	print("------------------------------------------------")

	try:
		print('\t', "ZTF -", np.sum(b.calculate_chi2(model=model, dataset=ztfDatasets)))
		for zd in ztfDatasets:
			try:
				print('\t\t', zd, "-", np.sum(b.calculate_chi2(model=model, dataset=zd)))
			except: 
				print("\t\t", zd, "Not found in model")
	except: pass

def print_all_models_chi2(b: phoebe.Bundle, normalize=False):
	for m in b.models:
		print_chi2(b, m, normalize)

def print_models_chi2(b: phoebe.Bundle, models: list[str], normalize=False):
	for m in models:
		if m not in b.models:
			print(f"{m} not found")
		else:
			print_chi2(b, m, normalize)