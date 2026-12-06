# Copyright (c) 2020, NVIDIA CORPORATION. All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#  * Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
#  * Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in the
#    documentation and/or other materials provided with the distribution.
#  * Neither the name of NVIDIA CORPORATION nor the names of its
#    contributors may be used to endorse or promote products derived
#    from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
# EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
# PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
# OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.



import sys, re, string, os, operator, math, datetime, random
import params as p
import common_functions as cf 

MAX_INJ = p.NUM_INJECTIONS
verbose = False
inj_mode = ""

#################################################################
# Helper function to filter countList by targeted Kernel IDs
#################################################################
def filter_count_list(countList):
    """
    Filters countList based on TARGET_KERNELS list or 
    START_KERNEL_ID and END_KERNEL_ID range defined in params.py.
    """
    target_ks = getattr(p, 'TARGET_KERNELS', None)
    start_k = getattr(p, 'START_KERNEL_ID', None)
    end_k = getattr(p, 'END_KERNEL_ID', None)

    filtered = []
    for item in countList:
        kcount = int(item[1])  # Physical Kernel ID index
        
        # Priority 1: Specific list of Kernel IDs
        if target_ks is not None and isinstance(target_ks, (list, tuple, set)):
            if kcount in target_ks:
                filtered.append(item)
        # Priority 2: Inclusive range of Kernel IDs [start_k, end_k]
        elif start_k is not None and end_k is not None:
            if start_k <= kcount <= end_k:
                filtered.append(item)
        # Priority 3: No filter applied
        else:
            filtered.append(item)

    return filtered

#################################################################
# Generate injection list of each
#   - app
#   - instruction group 
#   - bit-flip model
#################################################################
def write_injection_list_file(app, inj_mode, igid, bfm, num_injections, total_count, countList):
	if verbose:
		print ("total_count = %d, num_injections = %d" %(total_count, num_injections))
	fName = p.app_log_dir[app] + "/injection-list/mode" + inj_mode + "-igid" + str(igid) + ".bfm" + str(bfm) + "." + str(num_injections) + ".txt"
	print (fName)
	f = open(fName, "w")
	# TODO: MODIFICARE ID KERNEL
	while num_injections > 0 and  total_count != 0: # first two are kname and kcount
		num_injections -= 1
		injection_num = random.randint(0, total_count) # randomly select an injection index
		if igid == "rf":
			[inj_kname, inj_kcount, inj_icount] = cf.get_rf_injection_site_info(countList, injection_num, True) # convert injection index to [kname, kernel count, inst index]
			inj_op_id_seed = p.num_regs[app][inj_kname]*random.random() # register selection
		else:
			[inj_kname, inj_kcount, inj_icount] = cf.get_injection_site_info(countList, injection_num, igid) # convert injection index to [kname, kernel count, inst index]
			inj_op_id_seed = random.random()
		inj_bid_seed = random.random() 
		selected_str = inj_kname + " " + str(inj_kcount) + " " + str(inj_icount) + " " + str(inj_op_id_seed) + " " + str(inj_bid_seed) + " "
		if verbose:
			print ("%d/%d: Selected: %s" %(num_injections, total_count, selected_str))
		f.write(selected_str + "\n") # print injection site information
	f.close()

#################################################################
# Generate injection list of each app for 
# (1) RF AVF (for each error model)
# (2) instruction-level value injections (for each error model and instruction type)
# (3) instruction-level address injections (for each error model and instruction type)
#################################################################
def gen_lists(app, countList, inj_mode):
	if inj_mode == p.RF_MODE: # RF injection list
		total_count = cf.get_total_insts(countList, True) if inj_mode == p.RF_MODE else cf.get_total_insts(countList, False)
		for bfm in p.rf_bfm_list:
			write_injection_list_file(app, inj_mode, "rf", bfm, MAX_INJ, total_count, countList)
	elif inj_mode == p.INST_VALUE_MODE: # instruction value injections
		total_icounts = cf.get_total_counts(countList)
		for igid in p.inst_value_igid_bfm_map:
			for bfm in p.inst_value_igid_bfm_map[igid]:
				write_injection_list_file(app, inj_mode, igid, bfm, MAX_INJ, total_icounts[igid - p.NUM_INST_GROUPS], countList)
	elif inj_mode == p.INST_ADDRESS_MODE: # instruction value injections
		total_icounts = cf.get_total_counts(countList)
		for igid in p.inst_address_igid_bfm_map:
			for bfm in p.inst_address_igid_bfm_map[igid]: 
				write_injection_list_file(app, inj_mode, igid, bfm, MAX_INJ, total_icounts[igid - p.NUM_INST_GROUPS], countList)

#################################################################
# Starting point of the script
#################################################################
def main():
	# if len(sys.argv) == 2: 
	# 	inj_mode = sys.argv[1] # rf or inst_value or inst_address
	# else:
	# 	print ("Usage: ./script-name <rf or inst>")
	# 	print ("Only one mode is currently supported: inst_value")
	# 	exit(1)
	inj_mode = "inst_value" # we only support inst_value mode in NVBitFI as of now (March 25, 2020)
	
	# actual code that generates list per app is here
	for app in p.apps:
		print ("\nCreating list for %s ... " %(app))
		os.system("mkdir -p %s/injection-list" %p.app_log_dir[app]) # create directory to store injection list
	
		countList =  cf.read_inst_counts(p.app_log_dir[app], app)
		filteredCountList = filter_count_list(countList)

		if len(filteredCountList) == 0:
			print ("Error: Filtered countList is empty. Check START_KERNEL_ID / END_KERNEL_ID in params.py\n")
			sys.exit(-1)
			
		print (f"Targeting {len(filteredCountList)} kernel launch(es) out of {len(countList)} total.")
		total_count = cf.get_total_insts(filteredCountList, True) if inj_mode == p.RF_MODE else cf.get_total_insts(filteredCountList, False)
		if total_count == 0:
			print ("Something is not right. Total instruction count = 0\n")
			sys.exit(-1)
	
		gen_lists(app, filteredCountList, inj_mode)
		print ("Output: Check %s" %(p.app_log_dir[app] + "/injection-list/"))

if __name__ == "__main__":
    main()
