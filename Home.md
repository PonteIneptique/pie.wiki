Welcome to the pie wiki!


```python
if freeze_embeddings:
             for param in list(model.bert.embeddings.parameters()):
                 param.requires_grad = False
             print ("Froze Embedding Layer")

# freeze_layers is a string "1,2,3" representing layer number
   if freeze_layers is not "":
        layer_indexes = [int(x) for x in freeze_layers.split(",")]
        for layer_idx in layer_indexes:
             for param in list(model.bert.encoder.layer[layer_idx].parameters()):
                 param.requires_grad = False
             print ("Froze Layer: ", layer_idx)
```

https://github.com/huggingface/transformers/issues/400