import os
import numpy as np
from wrapper import TaurexWrapper

if __name__ == '__main__':
    # --- Example Usage ---

    if not os.path.exists('wavelengths_target.npy'):
        print("Creating a dummy wavelength file...")
        dummy_wavelengths = np.linspace(0.8, 2.0, 100)
        np.save('wavelengths_target.npy', dummy_wavelengths)

    planet_1_all_effects = {
        'planet_name': 'Hot Jupiter (All Effects)',
        'physical_parameters': {'planet_radius': 1.2, 'planet_mass': 0.8, 'planet_temp': 1200},
        'stellar_parameters': {'star_temperature': 6000, 'star_radius': 1.1, 'star_mass': 1.05},
        'atmosphere_parameters': {
            'atm_min_pressure': 1e-2, 'atm_max_pressure': 1e6,
            'molecules': {'H2O': 5e-4, 'CH4': 1e-6},
            'add_rayleigh': True, 'add_cia': True
        }
    }

    planet_2_rayleigh_only = {
        'planet_name': 'Warm Neptune (Rayleigh only)',
        'physical_parameters': {'planet_radius': 0.4, 'planet_mass': 0.1, 'planet_temp': 750},
        'stellar_parameters': {'star_temperature': 5500, 'star_radius': 0.9, 'star_mass': 0.95},
        'atmosphere_parameters': {
            'atm_min_pressure': 1e0, 'atm_max_pressure': 1e7,
            'molecules': {'H2O': 1e-3, 'CO2': 5e-5},
            'add_rayleigh': True, 'add_cia': False
        }
    }

    planet_3_absorption_only = {
        'planet_name': 'Hot Earth (Absorption only)',
        'physical_parameters': {'planet_radius': 0.2, 'planet_mass': 0.02, 'planet_temp': 900},
        'stellar_parameters': {'star_temperature': 5800, 'star_radius': 1.0, 'star_mass': 1.0},
        'atmosphere_parameters': {
            'atm_min_pressure': 1e-1, 'atm_max_pressure': 1e6,
            'molecules': {'H2O': 1e-3, 'CO': 1e-4}
        }
    }

    planet_4_cia_only = {
        'planet_name': 'Cold Neptune (CIA only)',
        'physical_parameters': {'planet_radius': 0.4, 'planet_mass': 0.1, 'planet_temp': 550},
        'stellar_parameters': {'star_temperature': 7500, 'star_radius': 0.9, 'star_mass': 0.95},
        'atmosphere_parameters': {
            'atm_min_pressure': 1e0, 'atm_max_pressure': 1e7,
            'molecules': {'H2O': 1e-3, 'CO2': 5e-5},
            'add_rayleigh': True, 'add_cia': False
        }
    }

    planet_5_all_effect_more_mol = {
        'planet_name': 'Cold Jupiter (All effects + more molecules)',
        'physical_parameters': {'planet_radius': 1.2, 'planet_mass': 0.8, 'planet_temp': 400},
        'stellar_parameters': {'star_temperature': 6000, 'star_radius': 1.1, 'star_mass': 1.05},
        'atmosphere_parameters': {
            'atm_min_pressure': 1e-2, 'atm_max_pressure': 1e6,
            'molecules': {'H2O': 5e-4, 'CH4': 1e-6, 'CO2': 1e-5, 'NH3': 1e-3, 'CO': 1e-4},
            'add_rayleigh': True, 'add_cia': True
        }
    }

    wrapper = TaurexWrapper(wl_simulation_path='wavelengths_target.npy')
    
    planets_to_run = [planet_1_all_effects, planet_2_rayleigh_only, planet_3_absorption_only, planet_4_cia_only, planet_5_all_effect_more_mol]
    wrapper.generate_spectra(planets_to_run, noise_level=2e-5, noise_mode='data')
    
    wrapper.plot_spectra(main_title="Spectra with Varied Atmospheric Contributions")
    
    wrapper.save_spectra()