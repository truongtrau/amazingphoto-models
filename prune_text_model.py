"""Makes the reduced text model and its vocabulary from text_model_int8.onnx and tokenizer.json.

python prune_text_model.py <folder with both files>      needs: numpy, onnx
"""
import json, re, sys
import onnx
from onnx import numpy_helper as nh

folder = sys.argv[1]
vocab = json.load(open(folder + '/tokenizer.json', encoding='utf-8'))['model']['vocab']
VI = 'ăâđêôơưàảãáạằẳẵắặầẩẫấậèẻẽéẹềểễếệìỉĩíịòỏõóọồổỗốộờởỡớợùủũúụừửữứựỳỷỹýỵ'
# Lower-case Latin and Vietnamese letters, digits, punctuation, single bytes and the four special tokens.
wanted = re.compile("^(▁?[a-z" + VI + "'’]+|▁?[0-9]|▁?[!-/:-@\\[-`{-~“”‘’–…]{1,2}|▁)$")
keep = sorted(i for t, i in vocab.items() if wanted.match(t) or re.fullmatch('<0x..>', t) or i < 4)
names = {i: t for t, i in vocab.items()}

model = onnx.load(folder + '/text_model_int8.onnx')
for x in model.graph.initializer:
    if x.name == 'text_model.embeddings.token_embedding.weight_quantized':
        x.CopyFrom(nh.from_array(nh.to_array(x)[keep].copy(), x.name))
onnx.save(model, folder + '/siglip2-b32-256-text-vi-en-int8.onnx')
with open(folder + '/siglip2-vocab-vi-en.txt', 'w', encoding='utf-8', newline='\n') as f:
    f.write('\n'.join(names[i] for i in keep) + '\n')
print(len(keep), 'of', len(vocab), 'tokens kept')
