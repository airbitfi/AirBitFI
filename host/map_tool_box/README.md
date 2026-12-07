# Description
This folder is supposed to be installed on the host side (which is where the whole simulation environment will be run). The folder contains the code for running simulations with the discretized version of Microsoft AirSim. 
# How to install
- Create a python environment (you can use also anaconda or miniconda) with python version 3.12.7. 
- Activate the environment. 
- Install the packages with the requirements.bat file, that I provided in this onedrive folder. It is strictly required to do that through the bat file to meet the library dependences constraints. The bat file contains one or more commands that are going to be executed sequentially (for linux user it works the same as a bash file). If you are using windows the bat file is an executable itself so you need to type the file path on the Command Line Interface (CLI) and run it. For Linux users, you can execute the bat file as it is a bash file. 
- Download the dataset in data/maps/of this dropbox: https://drive.google.com/file/d/1auAPeuFJl6NqC-o-_VLTGxOSEAyfNq3q/view?usp=drive_link
- Sort the items within the correct directories: the dataset AirSimNH.zip goes in the downloaded repo folder maps/ (if sensors parent folder is not available, you need to create it). 
- Unzip the AirSimNH.zip 
- Remove the file file_map.p that you find in AirSimNH/DepthV1/sensors unzipped folde
