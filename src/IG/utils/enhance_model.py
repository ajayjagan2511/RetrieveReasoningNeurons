import torch
import json
import random
import os
from collections import Counter, defaultdict


def pos_list2str(pos_list):
    return '@'.join([str(pos) for pos in pos_list])


def pos_str2list(pos_str):
    return [int(pos) for pos in pos_str.split('@')]


def enhance_neurons(args, model):
    ### identify neurons
    if(args.mode=="AS"):
        cn_file = os.path.join(args.cn_dir, f'gsm8k-{args.model_name}-cn_bag-context.json')
        print(f"Change context neurons in: {cn_file}")
        with open(cn_file, 'r') as fr:
            cn_bag_list = json.load(fr)
        cns = []
        cn_counter = Counter()
        for cn_bag in cn_bag_list:  
            for cn in cn_bag:
                cn_counter.update([pos_list2str(cn[:2])])
                
        # if args.do_random_cn == False and args.enhance_strength == 5:
        #     cn_op_file = os.path.join(args.cn_dir, f'gsm8k-{args.model_name}-cn_top_100.json')
        #     top_100 = cn_counter.most_common(100)
        #     cns = [[pos_str2list(cn_str[0]), cn_str[1]] for cn_str in top_100]
        #     with open(cn_op_file, 'w') as fw:
        #         json.dump(cns, fw, indent=4)

        # Determine number of neurons to select
        if args.percentage:
            # Use percentage of total available neurons
            total_neurons = len(cn_counter)
            num_neurons_to_select = max(1, int(total_neurons * args.enhance_cn_num / 100.0))
            print(f'Using percentage mode: {args.enhance_cn_num}% of {total_neurons} total neurons = {num_neurons_to_select} neurons')
        else:
            # Use absolute number
            num_neurons_to_select = args.enhance_cn_num
            print(f'Using absolute mode: {num_neurons_to_select} neurons')
        
        most_common_cn = cn_counter.most_common(num_neurons_to_select)
        print(most_common_cn)
        cns = [pos_str2list(cn_str[0]) for cn_str in most_common_cn]
        print(f'The number of changed neurons: {len(cns)}')

        if args.do_random_cn:
            cns = []
            for i in range(num_neurons_to_select):
                layer = random.randint(0, model.config.num_hidden_layers-1)
                pos = random.randint(0, model.config.intermediate_size-1)
                cns.append([layer, pos])

        ### enhance the weights of identified neurons
        for layer, pos in cns:
            with torch.no_grad():
                model.model.layers[layer].mlp.down_proj.weight[:, pos] *= args.enhance_strength
        if not args.do_random_cn:
            return model, most_common_cn
        else:
            return model, cns
        
    elif(args.mode=="JAS"):
        cn_file = os.path.join(args.cn_dir, f'gsm8k-{args.model_name}-down_proj-jas-context.rlt.jsonl')
        with open(cn_file, 'r') as fr:
            cn_bag_list = []
            for json_line in fr:
                line = json.loads(json_line)
                cn_bag_list.append(line)


        cns = []
        cn_counter = defaultdict(Counter)
        for cn_bag in cn_bag_list:
            for cn in cn_bag['jas_path']:
                # print(pos_list2str(cn[:1]))
                cn_counter[int(pos_list2str(cn[:1]))].update([pos_list2str(cn[:2])])

        num_neurons_to_select = int(args.enhance_cn_num)
        print(f'Using absolute mode: {num_neurons_to_select} neurons per layer')

        most_common_cn = [counter.most_common(num_neurons_to_select) for counter in cn_counter.values() if len(counter) > 0]
        print(most_common_cn)
        cns = [pos_str2list(cn_str[0]) for cn_list in most_common_cn for cn_str in cn_list]
        print(cns)
        print(f'The number of changed neurons: {len(cns)}')

        ### enhance the weights of identified neurons
        for layer, pos in cns:
            with torch.no_grad():
                model.model.layers[layer].mlp.down_proj.weight[:, pos] *= args.enhance_strength
            return model, cns

    elif(args.mode=="AP"):
        cn_file = os.path.join(args.cn_dir, f'gsm8k-{args.model_name}-down_proj-ap-context.rlt.jsonl')
        with open(cn_file, 'r') as fr:
            cn_bag_list = []
            for json_line in fr:
                line = json.loads(json_line)
                cn_bag_list.append(line)

        cns = []
        for cn_bag in cn_bag_list:
            for cn in cn_bag:
                cns.append(cn[:2])

        print(f'The number of changed neurons: {len(cns)}')
        print(cns)

        ### enhance the weights of identified neurons
        for layer, pos in cns:
            with torch.no_grad():
                model.model.layers[layer].mlp.down_proj.weight[:, pos] *= args.enhance_strength
            return model, cns


        


        
