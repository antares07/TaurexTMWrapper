import numpy as np
import matplotlib.pyplot as plt
from taurex.cache import OpacityCache, CIACache
import taurex.log
from taurex.pressure import SimplePressureProfile
from taurex.temperature import Isothermal
from taurex.planet import Planet
from taurex.stellar import BlackbodyStar
from taurex.model import TransmissionModel
from taurex.chemistry import TaurexChemistry, ConstantGas
from taurex.contributions import AbsorptionContribution, RayleighContribution, CIAContribution
from taurex.binning import FluxBinner
from warnings import filterwarnings
import multiprocessing
import os
import json
from tqdm import tqdm
import math

# --- Initial Setup ---
taurex.log.disableLogging()
# Please adjust these paths to your local Taurex opacity and CIA data
try:
    OpacityCache().set_opacity_path('/home/pagliaro/data/xsecs')
    CIACache().set_cia_path('/home/pagliaro/data/cia/hitran')
except (FileNotFoundError, NotADirectoryError):
    print("Warning: Could not find Taurex data paths. Please update them in the script.")
filterwarnings("ignore")
np.random.seed(42)


class TaurexWrapper:
    """
    A wrapper class for TauREx to simplify the generation, plotting, and saving
    of planetary atmospheric spectra.
    """

    def __init__(self, wl_simulation_path, opacity_path=None, cia_path=None):
        """
        Initializes the wrapper.

        Args:
            wl_simulation_path (str): Path to the .npy file containing the wavelength grid.
            opacity_path (str, optional): Path to the Taurex opacity data. Defaults to None.
            cia_path (str, optional): Path to the Taurex CIA data. Defaults to None.
        """
        if opacity_path:
            OpacityCache().set_opacity_path(opacity_path)
        if cia_path:
            CIACache().set_cia_path(cia_path)

        wl_simulation = np.load(wl_simulation_path)
        self.wn_simulation = np.sort(10000 / wl_simulation)
        self.binner = FluxBinner(wngrid=self.wn_simulation)
        self.spectra_results = []

    def _generate_single_spectrum(self, params):
        """
        Generates a single atmospheric spectrum using TauREx.

        Args:
            params (dict): A dictionary containing the parameters for the planet and star.

        Returns:
            tuple: A tuple containing (wavenumber, spectrum, planet_name).
        """
        phys_params = params['physical_parameters']
        star_params = params['stellar_parameters']
        atm_params = params['atmosphere_parameters']

        star = BlackbodyStar(temperature=star_params['star_temperature'],
                             radius=star_params['star_radius'],
                             mass=star_params['star_mass'])
        planet = Planet(planet_mass=phys_params['planet_mass'],
                        planet_radius=phys_params['planet_radius'])
        pressure_profile = SimplePressureProfile(nlayers=50,
                                                 atm_min_pressure=atm_params['atm_min_pressure'],
                                                 atm_max_pressure=atm_params['atm_max_pressure'])
        chemistry = TaurexChemistry(fill_gases=atm_params.get('fill_gases', ['H2', 'He']),
                                    ratio=atm_params.get('ratio', 0.17))
        for molecule, mix_ratio in atm_params['molecules'].items():
            chemistry.addGas(ConstantGas(molecule_name=molecule, mix_ratio=mix_ratio))

        isothermal = Isothermal(T=phys_params['planet_temp'])

        model = TransmissionModel(star=star,
                                  planet=planet,
                                  chemistry=chemistry,
                                  pressure_profile=pressure_profile,
                                  temperature_profile=isothermal)

        model.add_contribution(AbsorptionContribution())
        if atm_params.get('add_rayleigh', False):
            model.add_contribution(RayleighContribution())
        cia_param = atm_params.get('add_cia', False)
        if cia_param:
            cia_pairs = cia_param if isinstance(cia_param, list) else ['H2-H2', 'H2-He']
            model.add_contribution(CIAContribution(cia_pairs=cia_pairs))

        model.build()
        binned_wn, bin_spec, _, _ = self.binner.bin_model(model.model(wngrid=self.wn_simulation))

        return binned_wn, bin_spec, params.get('planet_name', 'Unknown Planet')

    def generate_spectra(self, planets, noise_level=0.0, noise_mode='errorbar'):
        """
        Generates spectra for one or more planets, with a progress bar.

        Args:
            planets (dict or list): A single planet parameter dictionary or a list of them.
            noise_level (float, optional): The level of Gaussian noise to add. Defaults to 0.0.
            noise_mode (str, optional): How to apply noise. 'errorbar' adds noise as an
                                       error bar, 'data' adds it directly to the spectrum.
                                       Defaults to 'errorbar'.
        """
        if isinstance(planets, dict):
            planets = [planets]

        results = []
        if len(planets) > 1:
            with multiprocessing.Pool() as pool:
                # Use tqdm to create a progress bar
                for result in tqdm(pool.imap(self._generate_single_spectrum, planets), total=len(planets), desc="Generating Spectra"):
                    results.append(result)
        else:
            results = [self._generate_single_spectrum(planets[0])]

        self.spectra_results = []
        for i, (wn, spec, name) in enumerate(results):
            noise = np.random.normal(0, noise_level, size=spec.shape)
            if noise_mode == 'data':
                noisy_spec = spec + noise
                error = np.full_like(spec, noise_level)
            else:
                noisy_spec = spec
                error = abs(noise) if noise_level > 0 else np.zeros_like(spec)

            self.spectra_results.append({
                'wavenumber': wn,
                'spectrum': noisy_spec,
                'error': error,
                'planet_name': name,
                'params': planets[i]
            })

        return self.spectra_results

    def plot_spectra(self, main_title="Planetary Spectra"):
        """
        Plots the generated spectra in separate subplots for clarity.

        Args:
            main_title (str, optional): The main title for the figure. Defaults to "Planetary Spectra".
        """
        if not self.spectra_results:
            print("No spectra to plot. Please generate them first.")
            return

        num_plots = len(self.spectra_results)
        if num_plots == 0:
            return
        
        # Calculate the grid size to be as square as possible
        cols = math.ceil(math.sqrt(num_plots))
        rows = math.ceil(num_plots / cols)

        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows), squeeze=False)
        fig.suptitle(main_title, fontsize=16)
        
        # Flatten the axes array for easy iteration
        axes = axes.flatten()

        for i, result in enumerate(self.spectra_results):
            ax = axes[i]
            wavelength = 10000 / result['wavenumber']
            ax.errorbar(wavelength, result['spectrum'], yerr=result['error'],
                        fmt='-o', markersize=3, label=result['planet_name'], alpha=0.8)
            ax.set_title(result['planet_name'])
            ax.set_xlabel("Wavelength ($μm$)")
            ax.set_ylabel("Transit Depth $(R_p/R_s)^2$")
            ax.grid(True, which='both', linestyle='--', linewidth=0.5)

        # Hide any unused subplots
        for i in range(num_plots, len(axes)):
            axes[i].set_visible(False)

        plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # Adjust layout to make room for suptitle
        plt.show()

    def save_spectra(self, output_dir="spectra_output"):
        """
        Saves the generated spectra to text files.

        Args:
            output_dir (str, optional): The directory to save the files in.
                                        Defaults to "spectra_output".
        """
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        for result in self.spectra_results:
            filename = os.path.join(output_dir, f"{result['planet_name'].replace(' ', '_')}_spectrum.txt")
            with open(filename, 'w') as f:
                phys = result['params']['physical_parameters']
                atm = result['params']['atmosphere_parameters']
                f.write(f"# Planet Name: {result['planet_name']}\n")
                f.write(f"# Planet Radius (R_jup): {phys['planet_radius']}\n")
                f.write(f"# Planet Mass (M_jup): {phys['planet_mass']}\n")
                f.write(f"# Planet Temperature (K): {phys['planet_temp']}\n")
                f.write(f"# Rayleigh Scattering: {atm.get('add_rayleigh', False)}\n")
                f.write(f"# CIA Contribution: {atm.get('add_cia', False)}\n\n")
                f.write("# --- Full Parameters ---\n")
                params_copy = result['params'].copy()
                f.write(f"# {json.dumps(params_copy, indent=4).replace(chr(10), chr(10) + '# ')}\n\n")
                f.write("# Wavenumber (cm^-1)    Wavelength (um)    Transit Depth    Error\n")
                wavelength_um = 10000 / result['wavenumber']
                np.savetxt(f, np.c_[result['wavenumber'], wavelength_um, result['spectrum'], result['error']],
                           fmt='%-20.4f %-18.4f %-16.8f %-16.8f')

            print(f"Saved spectrum to {filename}")