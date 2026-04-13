README for the data production of figure 3.9 or Fig. S3 in PhysRevLett.131.143602

FIRST STEP: Run the notebook 'Data_production_spectrum.ipynb'

#Set the maximum number of cpus for parallelization
#This is the current setting:

max_cpus=32 

#Change it to any number of cpus that you want to use.

#The notebook automatically saves the spectra for each iteration 
#If the notebook has completely finished, you can procede

SECOND STEP: Run the notebook 'Evaluation.ipynb'

#Latex command in the beginning of the file is commented it out and can be ignored

#First load spectra generated from the notebook 'Data_production_spectrum.ipynb' 

amp_rabi = np.load('output_21_07_23.npy', allow_pickle = True)

#The file "output_21_07_23.npy" has to be in the folder. It is very important that the notebook 'Data_production_spectrum.ipynb' has completely finished, otherwise there will be an error in the automated fits due to the length of the input arrays.

#For convenience, the output array is rearranged
#Explanation: The 'mag_num_arb_initial_averaging' saves the spectra as arrays 'spectra' = ['spectrum qubit', 'spectrum bare squeezed-magnon', 'spectrum ground state squeezed-magnon', 'spectrum excited state squeezed-magnon', 'spectrum bare magnon (spin flip)']
#Now the output is an array of the array described above corresponding to the input Rabi frequency array (['spectra at Rabi 0', 'spectra at Rabi 1', ..., 'spectra at Rabi 19'])
#The rearranging is in such a way the information for the qubit is extracted into one array, the information for the bare squeezed-magnon is extracted into one array, etc. 
#This is a bit more convenient for plotting, for instance, the qubit population or the mean magnon number vs Rabi frequency
#Note: Although we only need the qubit spectrum, I used the function 'mag_num_arb_initial_averaging' which also saves the magnon spectra. The function 'amplitude_arb_initial_averaging' (which only saves qubit data) would have been sufficient.
 
#The Lorentzian fits and calculation of the theory bars is completely automated.

#OPTIONAL: Save arrays and figures
