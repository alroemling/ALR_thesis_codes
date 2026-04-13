README for the data production of figure 3.10 or Fig. S4 in PhysRevLett.131.143602

FIRST STEP: Run the notebook 'Data_production_spectrum.ipynb'

#Set the maximum number of cpus for parallelization
#This is the current setting:

max_cpus=19 

#Change it to any number of cpus that you want to use.

#Load the input frequency ranges:

inp = np.load("input_chi0_N15.npy", allow_pickle = True) #load input

#The file "input_chi0_N15.npy" needs to be in the folder. The frequency ranges have been optimized in a previous step.


#The notebook automatically saves the spectra for each iteration 
#If the notebook has completely finished, you can procede

SECOND STEP: Run the notebook 'Evaluation_contrast.ipynb'

#Latex command in the beginning of the file is commented it out and can be ignored

#First load spectra generated from the notebook 'Data_production_spectrum.ipynb' and the frequency ranges

data_N15 = np.load('output_chi0_N15.npy', allow_pickle = True)
wd_N15 = np.load('input_chi0_N15.npy', allow_pickle = True)

#Both files ("output_chi0_N15.npy" and "input_chi0_N15.npy") have to be in the folder. It is very important that the notebook 'Data_production_spectrum.ipynb' has completely finished, otherwise there will be an error in the automated fits due to the length of the input arrays.

#The Lorentzian fits have to be done manually. For this sake, there is a panel with a plot so you can see the raw spectrum and extimate fitting parameters. For a check-up, the resulting fit will be plotted as well. 
#Right now, there already exists the file 'fit_chi0_N15.npy' which is an array containing all the fits. You can load it and also plot these fits.

#OPTIONAL: Save arrays and figures
#Right now, the command for saving data or figures are all commented out. If you want to save them, remove the comment
