"""Saved-tensor layer identity shared by group declarations and DeepEP hooks."""
import re


def offload_layer_scope(call_stack):
    text = str(call_stack)
    mtp = re.search(r'(?:^|[-/])MTPTransformerLayer(\d+)(?=$|[-/])', text)
    if mtp:
        depth = re.search(r'(?:^|[-/])MultiTokenPredictionLayer_(\d+)(?=$|[-/])', text)
        if depth is None:
            depth = re.search(r'(?:^|[-/])MTP(\d+)(?=$|[-/])', text)
        return f'MTP{depth.group(1) if depth else "0"}/MTPTransformerLayer{mtp.group(1)}'
    layer = re.search(r'(?:^|[-/])(TransformerLayer\d+)(?=$|[-/])', text)
    return layer.group(1) if layer else None
