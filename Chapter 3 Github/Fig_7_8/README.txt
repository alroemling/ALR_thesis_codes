README for the data production of figure 3.7 and 3.7

#These notebooks produce and evaluate data for plotting the contrast vs Rabi frequency for three different values of chi (Fig 3.7 or Fig S1 in PhysRevLett.131.143602) and qubit population and average ground state squeezed-magnon number (Fig 3.8 or Fig S2 in PhysRevLett.131.143602)

#The input values can be found in the notebook 'Data_production_spectrum.ipynb'

FIRST STEP: Run the notebook 'Data_production_spectrum.ipynb'

#Set the maximum number of cpus for parallelization
#This is the current setting:

max_cpus=32

#Change it to any number of cpus that you want to use.

#Load the input frequency ranges:

#The notebook automatically saves the spectra for each iteration 
#If the notebook has completely finished, you can procede

SECOND STEP: Run the notebook 'Evaluation.ipynb'

#Latex command in the beginning of the file is commented it out and can be ignored

#First load spectra generated from the notebook 'Data_production_spectrum.ipynb' 

amp_chi_diff = np.load('output_chi_rabi_21_07_23.npy', allow_pickle=True)

#The file "output_chi_rabi_21_07_23.npy" has to be in the folder. It is very important that the notebook 'Data_production_spectrum.ipynb' has completely finished, otherwise there will be an error in the automated fits due to the length of the input arrays.

#For convenience, the output array is rearranged
#Explanation: The 'mag_num_arb_initial_averaging' saves the spectra as arrays 'spectra' = ['spectrum qubit', 'spectrum bare squeezed-magnon', 'spectrum ground state squeezed-magnon', 'spectrum excited state squeezed-magnon', 'spectrum bare magnon (spin flip)']
#Now the output is an array of the array described above corresponding to the input Rabi frequency array (['spectra at Rabi 0', 'spectra at Rabi 1', ..., 'spectra at Rabi 19'])
#The rearranging is in such a way the information for the qubit is extracted into one array, the information for the bare squeezed-magnon is extracted into one array, etc. 
#This is a bit more convenient for plotting, for instance, the qubit population or the mean magnon number vs Rabi frequency

#The Lorentzian fits and calculation of contrast, qubit population and average ground state squeezed-magnon is completely automated.

#OPTIONAL: Plot individual spectra and their corresponding Lorentzian fit (for both the qubit and the magnon)
#You can do this after loading the raw data and performing the automated Lorentzian fits
#The code is written in such a way that you only need to change the indices l and j which encode the input coherent coupling strength and Rabi frequency
#It is explained in the code which numbers the indices l and j can be and what they encode

#Plot Fig S1
#Plot Fig S2

#OPTIONAL: Save arrays and figures
#Right now, the command for saving data or figures are all commented out. If you want to save them, remove the comment


