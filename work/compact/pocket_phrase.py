"""Load the local masked language model class."""


def classes(kind):
    from transformers import BertForMaskedLM, BertConfig, RobertaForMaskedLM, RobertaConfig

    return (BertForMaskedLM, BertConfig) if kind == "bert" else (RobertaForMaskedLM, RobertaConfig)
