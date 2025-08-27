#!/bin/bash
#SBATCH --job-name=plot_accuracy_graph_enhanced
#SBATCH --output="plots/accuracy_graphs/o_plot_accuracy_graph_%j.out"
#SBATCH --error="plots/accuracy_graphs/err_plot_accuracy_graph_%j.out"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1  
#SBATCH --mem=2G           
#SBATCH --time=0:10:00 

module purge
module load WebProxy
module load CUDA/12.4.0
module load GCC/11.3.0
export http_proxy=http://10.73.132.63:8080
export https_proxy=http://10.73.132.63:8080

PROJECT_DIR="/scratch/user/ajayjagan2511/retrieve_COT_neurons"
cd $PROJECT_DIR
export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH}"

echo "PYTHONPATH: $PYTHONPATH"

COMPUTE_NODE=$(hostname -s)

source ~/.bashrc
conda activate IRCAN

echo "Job started at $(date)"
echo "Running on ${COMPUTE_NODE}.grace2.hprc.tamu.edu"

# Install required packages if not available
pip install seaborn pandas --quiet

# Use first argument to specify plot types, or default to 'all'
PLOT_TYPES=${1:-"['all']"}

echo "Generating plots with types: $PLOT_TYPES"

python plot_accuracy_graph_enhanced.py \
    --title "Enhancement Rates vs Flexible-Accuracy / Neuron Percentage -Flexible - IG Llama-3.1-8B-Instruct" \
--input_lists "[[1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0]]" \
--output_lists "[[0.47336997725549657, 0.4709059893858984, 0.4630401819560273, 0.45545868081880214], [0.4727065959059894, 0.4700530705079606, 0.46739954510993176, 0.46086050037907506], [0.46967399545109934, 0.46142911296436695, 0.4589651250947688, 0.4532789992418499], [0.46853677028051555, 0.45953373768006067, 0.45545868081880214, 0.44607657316148597], [0.4678733889310083, 0.4584912812736922, 0.45346853677028054, 0.4456974981046247]]" \
--name "['1.0% Neurons', '1.25% Neurons', '3.0% Neurons', '3.25% Neurons', '3.5% Neurons']" \
--color "['red', 'blue', 'green', 'orange', 'purple']" \
    --x_label "Enhancement Rate" \
    --y_label "Flexible-Accuracy" \
    --baselines "[0.4715693707354056]" \
    --baseline_labels "['Normal']" \
    --baseline_colors "['black']" \
    --plot_types "['all']" \
    --output_path ../plots/accuracy_graphs/IG_llama3.1_1024_gsm_plus_earlier_incorrect_200_full_smaller/flexible/Enhanced_Accuracy_Analysis.png


python plot_accuracy_graph_enhanced.py \
    --title "Enhancement Rates vs Strict-Accuracy / Neuron Percentage - Strict - IG Llama-3.1-8B-Instruct" \
--input_lists "[[1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0]]" \
--output_lists "[[0.3501705837755876, 0.35547763457164516, 0.3499810462471569, 0.3431576952236543], [0.34893858984078846, 0.3501705837755876, 0.3479909021986353, 0.3454321455648218], [0.3454321455648218, 0.3450530705079606, 0.3424943138741471, 0.3382297194844579], [0.3457164518574678, 0.3411675511751327, 0.33813495072024263, 0.3316906747536012], [0.34420015163002277, 0.34268385140257773, 0.33908263836239577, 0.3363343442001516]]" \
--name "['1.0% Neurons', '1.25% Neurons', '3.0% Neurons', '3.25% Neurons', '3.5% Neurons']" \
--color "['red', 'blue', 'green', 'orange', 'purple']" \
    --x_label "Enhancement Rate" \
    --y_label "Strict-Accuracy" \
    --baselines "[0.3405989385898408]" \
    --baseline_labels "['Normal']" \
    --baseline_colors "['black']" \
    --plot_types "['all']" \
    --output_path ../plots/accuracy_graphs/IG_llama3.1_1024_gsm_plus_earlier_incorrect_200_full_smaller/strict/Enhanced_Accuracy_Analysis.png

python plot_accuracy_graph_enhanced.py \
    --title "Enhancement Rates vs Custom-Accuracy / Neuron Percentage - Custom - IG Llama-3.1-8B-Instruct" \
--input_lists "[[1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0]]" \
--output_lists "[[0.5574, 0.5538, 0.5449, 0.538], [0.5566, 0.5524, 0.5488, 0.5426], [0.5535, 0.547, 0.5451, 0.5422], [0.5518, 0.5415, 0.5374, 0.5311], [0.5502, 0.5399, 0.5366, 0.5297]]" \
--name "['1.0% Neurons', '1.25% Neurons', '3.0% Neurons', '3.25% Neurons', '3.5% Neurons']" \
--color "['red', 'blue', 'green', 'orange', 'purple']" \
    --x_label "Enhancement Rate" \
    --y_label "Custom-Accuracy" \
    --baselines "[0.556]" \
    --baseline_labels "['Normal']" \
    --baseline_colors "['black']" \
    --plot_types "['all']" \
    --output_path ../plots/accuracy_graphs/IG_llama3.1_1024_gsm_plus_earlier_incorrect_200_full_smaller/custom/Enhanced_Accuracy_Analysis.png












python plot_accuracy_graph_enhanced.py \
    --title "Enhancement Rates vs Flexible-Accuracy / Neuron Percentage -Flexible - IG Llama-3.1-814B-Instruct" \
--input_lists "[[1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0]]" \
--output_lists "[[0.7043214556482184, 0.7028051554207733, 0.6990144048521607, 0.6777862016679302], [0.7134192570128886, 0.6997725549658832, 0.7028051554207733, 0.7020470053070508], [0.7035633055344959, 0.7005307050796058, 0.6937073540561031, 0.6884003032600455], [0.7012888551933283, 0.6929492039423806, 0.686125852918878, 0.6838514025777104], [0.7065959059893859, 0.6944655041698257, 0.6868840030326004, 0.6838514025777104]]" \
--name "['1.0% Neurons', '1.25% Neurons', '3.0% Neurons', '3.25% Neurons', '3.5% Neurons']" \
--color "['red', 'blue', 'green', 'orange', 'purple']" \
    --x_label "Enhancement Rate" \
    --y_label "Flexible-Accuracy" \
    --baselines "[0.7156937073540561]" \
    --baseline_labels "['Normal']" \
    --baseline_colors "['black']" \
    --plot_types "['all']" \
    --output_path ../plots/accuracy_graphs/IG_llama3.1_1024_gsm8k_earlier_incorrect_200_full_smaller/flexible/Enhanced_Accuracy_Analysis.png


python plot_accuracy_graph_enhanced.py \
    --title "Enhancement Rates vs Strict-Accuracy / Neuron Percentage - Strict - IG Llama-3.1-814B-Instruct" \
--input_lists "[[1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0]]" \
--output_lists "[[0.5572403335860501, 0.558756633813495, 0.5526914329037149, 0.5451099317664898], [0.5595147839272175, 0.5489006823351024, 0.558756633813495, 0.5617892342683851], [0.5443517816527672, 0.5382865807429871, 0.5428354814253222, 0.5322213798332069], [0.5405610310841547, 0.5367702805155421, 0.5405610310841547, 0.5390447308567097], [0.5496588324488249, 0.5549658832448825, 0.5398028809704322, 0.533737680060652]]" \
--name "['1.0% Neurons', '1.25% Neurons', '3.0% Neurons', '3.25% Neurons', '3.5% Neurons']" \
--color "['red', 'blue', 'green', 'orange', 'purple']" \
    --x_label "Enhancement Rate" \
    --y_label "Strict-Accuracy" \
    --baselines "[0.5549658832448825]" \
    --baseline_labels "['Normal']" \
    --baseline_colors "['black']" \
    --plot_types "['all']" \
    --output_path ../plots/accuracy_graphs/IG_llama3.1_1024_gsm8k_earlier_incorrect_200_full_smaller/strict/Enhanced_Accuracy_Analysis.png

python plot_accuracy_graph_enhanced.py \
    --title "Enhancement Rates vs Custom-Accuracy / Neuron Percentage - Custom - IG Llama-3.1-814B-Instruct" \
--input_lists "[[1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0]]" \
--output_lists "[[0.7074, 0.7036, 0.702, 0.6839], [0.718, 0.7051, 0.7051, 0.7058], [0.7051, 0.7119, 0.7036, 0.696], [0.702, 0.7051, 0.6952, 0.6884], [0.7089, 0.7058, 0.6945, 0.6892]]" \
--name "['1.0% Neurons', '1.25% Neurons', '3.0% Neurons', '3.25% Neurons', '3.5% Neurons']" \
--color "['red', 'blue', 'green', 'orange', 'purple']" \
    --x_label "Enhancement Rate" \
    --y_label "Custom-Accuracy" \
    --baselines "[0.7172]" \
    --baseline_labels "['Normal']" \
    --baseline_colors "['black']" \
    --plot_types "['all']" \
    --output_path ../plots/accuracy_graphs/IG_llama3.1_1024_gsm8k_earlier_incorrect_200_full_smaller/custom/Enhanced_Accuracy_Analysis.png

echo "Job finished at $(date)"

# List generated files
echo "Generated files:"
ls -la plots/accuracy_graphs/Enhanced_Accuracy_Analysis*.png 2>/dev/null || echo "No files found - check for errors above"







python plot_accuracy_graph_enhanced.py \
    --title "Enhancement Rates vs Flexible-Accuracy / Neuron Percentage -Flexible - IG Qwen-3-4B" \
--input_lists "[[1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0]]" \
--output_lists "[[0.6127748294162244, 0.6097422289613343, 0.6076573161485974, 0.6041508718726308], [0.6119219105382866, 0.6097422289613343, 0.6080363912054587, 0.6055724033358605], [0.6124905231235784, 0.609647460197119, 0.6059514783927218, 0.6002653525398028], [0.6118271417740713, 0.6071834723275209, 0.604245640636846, 0.5931576952236542], [0.6121114480667172, 0.6087945413191812, 0.6015921152388173, 0.5880401819560273]]" \
--name "['1.0% Neurons', '1.25% Neurons', '3.0% Neurons', '3.25% Neurons', '3.5% Neurons']" \
--color "['red', 'blue', 'green', 'orange', 'purple']" \
    --x_label "Enhancement Rate" \
    --y_label "Flexible-Accuracy" \
    --baselines "[0.6154283548142532]" \
    --baseline_labels "['Normal']" \
    --baseline_colors "['black']" \
    --plot_types "['all']" \
    --output_path ../plots/accuracy_graphs/IG_qwen3-4b_1024_gsm_plus_earlier_incorrect_200_full_smaller/flexible/Enhanced_Accuracy_Analysis.png


python plot_accuracy_graph_enhanced.py \
    --title "Enhancement Rates vs Strict-Accuracy / Neuron Percentage - Strict - IG Qwen-3-4B" \
--input_lists "[[1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0]]" \
--output_lists "[[0.5380022744503412, 0.5317475360121304, 0.5259666413949962, 0.5152577710386657], [0.535822592873389, 0.5291887793783169, 0.5223654283548143, 0.5129833206974981], [0.5390447308567097, 0.5334533737680061, 0.5306103108415466, 0.5294730856709629], [0.5362964366944655, 0.5289992418498862, 0.5246398786959818, 0.5174374526156179], [0.5368650492797574, 0.5293783169067475, 0.5208491281273692, 0.5140257771038665]]" \
--name "['1.0% Neurons', '1.25% Neurons', '3.0% Neurons', '3.25% Neurons', '3.5% Neurons']" \
--color "['red', 'blue', 'green', 'orange', 'purple']" \
    --x_label "Enhancement Rate" \
    --y_label "Strict-Accuracy" \
    --baselines "[0.5429302501895376]" \
    --baseline_labels "['Normal']" \
    --baseline_colors "['black']" \
    --plot_types "['all']" \
    --output_path ../plots/accuracy_graphs/IG_qwen3-4b_1024_gsm_plus_earlier_incorrect_200_full_smaller/strict/Enhanced_Accuracy_Analysis.png

python plot_accuracy_graph_enhanced.py \
    --title "Enhancement Rates vs Custom-Accuracy / Neuron Percentage - Custom - IG Qwen-3-4B" \
--input_lists "[[1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0]]" \
--output_lists "[[0.7136, 0.7101, 0.7065, 0.7026], [0.7119, 0.7093, 0.7078, 0.7027], [0.7129, 0.7088, 0.7076, 0.6993], [0.7118, 0.7066, 0.7045, 0.6898], [0.7122, 0.7088, 0.7008, 0.6842]]" \
--name "['1.0% Neurons', '1.25% Neurons', '3.0% Neurons', '3.25% Neurons', '3.5% Neurons']" \
--color "['red', 'blue', 'green', 'orange', 'purple']" \
    --x_label "Enhancement Rate" \
    --y_label "Custom-Accuracy" \
    --baselines "[0.7173]" \
    --baseline_labels "['Normal']" \
    --baseline_colors "['black']" \
    --plot_types "['all']" \
    --output_path ../plots/accuracy_graphs/IG_qwen3-4b_1024_gsm_plus_earlier_incorrect_200_full_smaller/custom/Enhanced_Accuracy_Analysis.png












python plot_accuracy_graph_enhanced.py \
    --title "Enhancement Rates vs Flexible-Accuracy / Neuron Percentage -Flexible - IG Qwen-3-4B" \
--input_lists "[[1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0]]" \
--output_lists "[[0.8301743745261562, 0.8354814253222138, 0.8286580742987112, 0.8301743745261562], [0.8385140257771039, 0.8316906747536013, 0.8263836239575436, 0.8301743745261562], [0.8377558756633814, 0.8339651250947687, 0.8309325246398787, 0.819560272934041], [0.8309325246398787, 0.8354814253222138, 0.824109173616376, 0.8134950720242609], [0.8339651250947687, 0.8316906747536013, 0.8233510235026535, 0.8119787717968158]]" \
--name "['1.0% Neurons', '1.25% Neurons', '3.0% Neurons', '3.25% Neurons', '3.5% Neurons']" \
--color "['red', 'blue', 'green', 'orange', 'purple']" \
    --x_label "Enhancement Rate" \
    --y_label "Flexible-Accuracy" \
    --baselines "[0.8309325246398787]" \
    --baseline_labels "['Normal']" \
    --baseline_colors "['black']" \
    --plot_types "['all']" \
    --output_path ../plots/accuracy_graphs/IG_qwen3-4b_1024_gsm8k_earlier_incorrect_200_full_smaller/flexible/Enhanced_Accuracy_Analysis.png


python plot_accuracy_graph_enhanced.py \
    --title "Enhancement Rates vs Strict-Accuracy / Neuron Percentage - Strict - IG Qwen-3-4B" \
--input_lists "[[1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0]]" \
--output_lists "[[0.7998483699772555, 0.8081880212282032, 0.796057619408643, 0.7831690674753601], [0.8021228203184231, 0.7945413191811979, 0.7831690674753601, 0.7725549658832449], [0.8074298711144806, 0.8028809704321456, 0.7998483699772555, 0.7869598180439727], [0.8043972706595905, 0.796057619408643, 0.7915087187263078, 0.7778620166793025], [0.8043972706595905, 0.7937831690674754, 0.7846853677028052, 0.7740712661106899]]" \
--name "['1.0% Neurons', '1.25% Neurons', '3.0% Neurons', '3.25% Neurons', '3.5% Neurons']" \
--color "['red', 'blue', 'green', 'orange', 'purple']" \
    --x_label "Enhancement Rate" \
    --y_label "Strict-Accuracy" \
    --baselines "[0.800606520090978]" \
    --baseline_labels "['Normal']" \
    --baseline_colors "['black']" \
    --plot_types "['all']" \
    --output_path ../plots/accuracy_graphs/IG_qwen3-4b_1024_gsm8k_earlier_incorrect_200_full_smaller/strict/Enhanced_Accuracy_Analysis.png

python plot_accuracy_graph_enhanced.py \
    --title "Enhancement Rates vs Custom-Accuracy / Neuron Percentage - Custom - IG Qwen-3-4B" \
--input_lists "[[1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0]]" \
--output_lists "[[0.8378, 0.8415, 0.837, 0.8385], [0.8453, 0.8393, 0.8317, 0.8355], [0.8453, 0.8431, 0.8355, 0.8264], [0.8385, 0.8446, 0.8287, 0.8203], [0.84, 0.8393, 0.8271, 0.8196]]" \
--name "['1.0% Neurons', '1.25% Neurons', '3.0% Neurons', '3.25% Neurons', '3.5% Neurons']" \
--color "['red', 'blue', 'green', 'orange', 'purple']" \
    --x_label "Enhancement Rate" \
    --y_label "Custom-Accuracy" \
    --baselines "[0.8393]" \
    --baseline_labels "['Normal']" \
    --baseline_colors "['black']" \
    --plot_types "['all']" \
    --output_path ../plots/accuracy_graphs/IG_qwen3-4b_1024_gsm8k_earlier_incorrect_200_full_smaller/custom/Enhanced_Accuracy_Analysis.png








python plot_accuracy_graph_enhanced.py \
    --title "Enhancement Rates vs Flexible-Accuracy / Neuron Percentage -Flexible - IG Qwen-2.5-14B-Instruct" \
--input_lists "[[1.0, 1.1, 1.2, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0], [1.0, 1.1, 1.2, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0], [1.0, 1.1, 1.2, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0]]" \
--output_lists "[[0.5998862774829417, 0.6009287338893101, 0.599981046247157, 0.6010235026535254, 0.6009287338893101, 0.5992228961334344, 0.5986542835481425, 0.5993176648976497, 0.5978013646702047, 0.5997915087187263, 0.6009287338893101], [0.6001705837755875, 0.6006444275966641, 0.599981046247157, 0.6008339651250948, 0.6010235026535254, 0.5992228961334344, 0.5986542835481425, 0.5990333586050038, 0.59789613343442, 0.5997915087187263, 0.6011182714177407], [0.6001705837755875, 0.6007391963608795, 0.5998862774829417, 0.6006444275966641, 0.6009287338893101, 0.5993176648976497, 0.5987490523123579, 0.5990333586050038, 0.59789613343442, 0.599696739954511, 0.6009287338893101]]" \
--name "['1.0% Neurons', '2.0% Neurons', '3.0% Neurons']" \
--color "['red', 'blue', 'green']" \
    --x_label "Enhancement Rate" \
    --y_label "Flexible-Accuracy" \
    --baselines "[0.5998862774829417]" \
    --baseline_labels "['Normal']" \
    --baseline_colors "['black']" \
    --plot_types "['all']" \
    --output_path ../plots/accuracy_graphs/JAS/IG_qwen2.5_1024_gsm_plus_earlier_incorrect_200/flexible/Enhanced_Accuracy_Analysis.png


python plot_accuracy_graph_enhanced.py \
    --title "Enhancement Rates vs Strict-Accuracy / Neuron Percentage - Strict - IG Qwen-2.5-14B-Instruct" \
--input_lists "[[1.0, 1.1, 1.2, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0], [1.0, 1.1, 1.2, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0], [1.0, 1.1, 1.2, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0]]" \
--output_lists "[[0.2944465504169826, 0.29482562547384383, 0.2930250189537528, 0.29198256254738436, 0.2909401061410159, 0.29027672479150873, 0.29141394996209247, 0.2881918119787718, 0.2876231993934799, 0.28828658074298713, 0.28857088703563305], [0.29482562547384383, 0.29510993176648975, 0.29283548142532223, 0.2918877937831691, 0.29112964366944655, 0.29037149355572406, 0.29141394996209247, 0.2884761182714177, 0.28781273692191056, 0.28828658074298713, 0.2884761182714177], [0.29482562547384383, 0.2950151630022744, 0.29283548142532223, 0.29198256254738436, 0.2910348749052312, 0.29046626231993933, 0.2915087187263078, 0.28857088703563305, 0.28790750568612583, 0.2881918119787718, 0.28857088703563305]]" \
--name "['1.0% Neurons', '2.0% Neurons', '3.0% Neurons']" \
--color "['red', 'blue', 'green']" \
    --x_label "Enhancement Rate" \
    --y_label "Strict-Accuracy" \
    --baselines "[0.2944465504169826]" \
    --baseline_labels "['Normal']" \
    --baseline_colors "['black']" \
    --plot_types "['all']" \
    --output_path ../plots/accuracy_graphs/JAS/IG_qwen2.5_1024_gsm_plus_earlier_incorrect_200/strict/Enhanced_Accuracy_Analysis.png

python plot_accuracy_graph_enhanced.py \
    --title "Enhancement Rates vs Custom-Accuracy / Neuron Percentage - Custom - IG Qwen-2.5-14B-Instruct" \
--input_lists "[[1.0, 1.1, 1.2, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0], [1.0, 1.1, 1.2, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0], [1.0, 1.1, 1.2, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0]]" \
--output_lists "[[0.717, 0.7179, 0.7174, 0.719, 0.7178, 0.7162, 0.7172, 0.7169, 0.717, 0.7171, 0.719], [0.7171, 0.7176, 0.7174, 0.7185, 0.718, 0.7163, 0.7173, 0.7167, 0.7169, 0.7171, 0.7194], [0.7171, 0.7177, 0.7174, 0.7185, 0.7181, 0.7163, 0.7172, 0.7168, 0.7169, 0.717, 0.719]]" \
--name "['1.0% Neurons', '2.0% Neurons', '3.0% Neurons']" \
--color "['red', 'blue', 'green']" \
    --x_label "Enhancement Rate" \
    --y_label "Custom-Accuracy" \
    --baselines "[0.717]" \
    --baseline_labels "['Normal']" \
    --baseline_colors "['black']" \
    --plot_types "['all']" \
    --output_path ../plots/accuracy_graphs/JAS/IG_qwen2.5_1024_gsm_plus_earlier_incorrect_200/custom/Enhanced_Accuracy_Analysis.png












python plot_accuracy_graph_enhanced.py \
    --title "Enhancement Rates vs Flexible-Accuracy / Neuron Percentage -Flexible - IG Qwen-2.5-14B-Instruct" \
--input_lists "[[1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0]]" \
--output_lists "[[0.7043214556482184, 0.7028051554207733, 0.6990144048521607, 0.6777862016679302], [0.7134192570128886, 0.6997725549658832, 0.7028051554207733, 0.7020470053070508], [0.7035633055344959, 0.7005307050796058, 0.6937073540561031, 0.6884003032600455], [0.7012888551933283, 0.6929492039423806, 0.686125852918878, 0.6838514025777104], [0.7065959059893859, 0.6944655041698257, 0.6868840030326004, 0.6838514025777104]]" \
--name "['1.0% Neurons', '1.25% Neurons', '3.0% Neurons', '3.25% Neurons', '3.5% Neurons']" \
--color "['red', 'blue', 'green', 'orange', 'purple']" \
    --x_label "Enhancement Rate" \
    --y_label "Flexible-Accuracy" \
    --baselines "[0.7156937073540561]" \
    --baseline_labels "['Normal']" \
    --baseline_colors "['black']" \
    --plot_types "['all']" \
    --output_path ../plots/accuracy_graphs/JAS/IG_qwen2.5_1024_gsm_plus_earlier_incorrect_200/flexible/Enhanced_Accuracy_Analysis.png


python plot_accuracy_graph_enhanced.py \
    --title "Enhancement Rates vs Strict-Accuracy / Neuron Percentage - Strict - IG Qwen-2.5-14B-Instruct" \
--input_lists "[[1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0]]" \
--output_lists "[[0.5572403335860501, 0.558756633813495, 0.5526914329037149, 0.5451099317664898], [0.5595147839272175, 0.5489006823351024, 0.558756633813495, 0.5617892342683851], [0.5443517816527672, 0.5382865807429871, 0.5428354814253222, 0.5322213798332069], [0.5405610310841547, 0.5367702805155421, 0.5405610310841547, 0.5390447308567097], [0.5496588324488249, 0.5549658832448825, 0.5398028809704322, 0.533737680060652]]" \
--name "['1.0% Neurons', '1.25% Neurons', '3.0% Neurons', '3.25% Neurons', '3.5% Neurons']" \
--color "['red', 'blue', 'green', 'orange', 'purple']" \
    --x_label "Enhancement Rate" \
    --y_label "Strict-Accuracy" \
    --baselines "[0.5549658832448825]" \
    --baseline_labels "['Normal']" \
    --baseline_colors "['black']" \
    --plot_types "['all']" \
    --output_path ../plots/accuracy_graphs/JAS/IG_qwen2.5_1024_gsm_plus_earlier_incorrect_200/strict/Enhanced_Accuracy_Analysis.png

python plot_accuracy_graph_enhanced.py \
    --title "Enhancement Rates vs Custom-Accuracy / Neuron Percentage - Custom - IG Qwen-2.5-14B-Instruct" \
--input_lists "[[1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0], [1.25, 1.5, 1.75, 2.0]]" \
--output_lists "[[0.7074, 0.7036, 0.702, 0.6839], [0.718, 0.7051, 0.7051, 0.7058], [0.7051, 0.7119, 0.7036, 0.696], [0.702, 0.7051, 0.6952, 0.6884], [0.7089, 0.7058, 0.6945, 0.6892]]" \
--name "['1.0% Neurons', '1.25% Neurons', '3.0% Neurons', '3.25% Neurons', '3.5% Neurons']" \
--color "['red', 'blue', 'green', 'orange', 'purple']" \
    --x_label "Enhancement Rate" \
    --y_label "Custom-Accuracy" \
    --baselines "[0.7172]" \
    --baseline_labels "['Normal']" \
    --baseline_colors "['black']" \
    --plot_types "['all']" \
    --output_path ../plots/accuracy_graphs/JAS/IG_qwen2.5_1024_gsm_plus_earlier_incorrect_200/custom/Enhanced_Accuracy_Analysis.png    