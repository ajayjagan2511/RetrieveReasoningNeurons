import torch
import json
import random
import os
from collections import Counter


def pos_list2str(pos_list):
    return '@'.join([str(pos) for pos in pos_list])


def pos_str2list(pos_str):
    return [int(pos) for pos in pos_str.split('@')]


def enhance_neurons(args, model):
    ### identify neurons
    cn_file = os.path.join(args.cn_dir, f'gsm8k-{args.model_name}-cn_bag-context.json')
    print(f"Change context neurons in: {cn_file}")
    with open(cn_file, 'r') as fr:
        cns = json.load(fr)
    
    cns = [[item[0], item[1]] for item in cns]
    
    if args.percentage:
        neurons_to_select = max(1, int(len(cns) * args.enhance_cn_num / 100))
        print(f'The number of changed neurons:{neurons_to_select}/{len(cns)}')
        cns = cns[:neurons_to_select]       
    else:
        cns = cns[:args.enhance_cn_num]
        print(f'The number of changed neurons: {len(cns)}')
    print(cns)
    

    if args.do_random_cn:
        cns = []
        for i in range(args.enhance_cn_num):
            layer = random.randint(0, model.config.num_hidden_layers-1)
            pos = random.randint(0, model.config.intermediate_size-1)
            cns.append([layer, pos])

    ### enhance the weights of identified neurons
    for layer, pos in cns:
        with torch.no_grad():
            model.model.layers[layer].mlp.down_proj.weight[:, pos] *= args.enhance_strength
    if not args.do_random_cn:
        return model, cns
    else:
        return model, cns