README for the data production of figure 3.11 or Fig. S5 in PhysRevLett.131.143602

FIRST STEP: Run the notebook 'Data_production_spectrum.ipynb'

#Set the maximum number of cpus for parallelization
#This is the current setting:

max_cpus=8 

#Change it to any number of cpus that you want to use.

#Load the input frequency ranges:

wd25 = np.load("wd_range_r045_N50.npy", allow_pickle = True)

#The file "wd_range_r045_N50.npy" needs to be in the folder. The frequency ranges have been optimized in a previous step.


#The notebook automatically saves the spectra for each iteration 
#If the notebook has completely finished, you can procede

SECOND STEP: Run the notebook 'Evaluation_contrast.ipynb'

#Latex command in the beginning of the file is commented it out and can be ignored

#First load spectra generated from the notebook 'Data_production_spectrum.ipynb' and the frequency ranges

arr_r045_hp = np.load("result_r045_N50.npy",allow_pickle=True)
wd25 = np.load("wd_range_r045_N50.npy", allow_pickle = True)

#Both files ("result_r045_N50.npy" and "wd_range_r045_N50.npy") have to be in the folder. It is very important that the notebook 'Data_production_spectrum.ipynb' has completely finished, otherwise there will be an error in the automated fits due to the length of the input arrays.

#The Lorentzian fits and calculation of contrast is completely automated.

#OPTIONAL: Save arrays and figures
#Right now, the command for saving data or figures are all commented out. If you want to save them, remove the comment

#Extra: Plot individual spectra and their corresponding Lorentzian fit
#You can do this after loeading the raw data and performing the automated Lorentzian fits
#The code is written in such a way that you only need to change the indices i and k which encode the input qubit frequency and the coherent coupling strength
#It is explained in the code which numbers the indices i and k can be and what they encode







