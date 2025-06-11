import argparse
import json
import os

def main():
    parser = argparse.ArgumentParser(description="Compare outputs of two models.")
    parser.add_argument("--model1_output", type=str, required=True, help="Path to the output of the first model.")
    parser.add_argument("--model2_output", type=str, required=True, help="Path to the output of the second model.")
    args = parser.parse_args()
        
    o1 = args.model1_output
    o2 = args.model2_output

    with open(o1, 'r') as f1, open(o2, 'r') as f2:
        output1 = json.load(f1)
        output2 = json.load(f2)
    
    data1 = []
    data2 = []
    for json_line in output1:
        line = json.loads(json_line)
        data1.append(line)
    for json_line in output2:
        line = json.loads(json_line)
        data2.append(line)
    
    total1 = 0
    total2 = 0
    correct1 = 0
    correct2 = 0
    for i in range(len(data1)):
        if data1[i]['pred_label'] != "":
            if data1[i]['pred_label'] != data1[i]['final_answer']:
                correct1 += 1
            total1 += 1
    
    for i in range(len(data2)):
        if data2[i]['pred_label'] != "":
            if data2[i]['pred_label'] != data2[i]['final_answer']:
                correct2 += 1
            total2 += 1

    print(f"Output 1: Correct = {correct1}, Total = {total1}, acc = ({(correct1/total1)*100:.2f}%)")
    print(f"Output 2: Correct = {correct2}, Total = {total2}, acc = ({(correct2/total2)*100:.2f}%)")

if __name__ == "__main__":
    main()

# script
# python utils/compare_outputs.py --model1_output ./eval_results/dev_results/AddSub/outputs/AddSub-llama-2-7b-chat-1-1.0-prediction.json --model2_output ./eval_results/dev_results/AddSub/outputs/AddSub-llama-2-7b-chat-1-1.0-prediction.json/path/to/model2/output.json