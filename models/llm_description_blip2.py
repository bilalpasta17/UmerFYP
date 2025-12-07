import torch
from types import MethodType
from lavis.models import load_model_and_preprocess

# -------------------------------------------------
#  BLIP2-T5 as used in Exp-CLIP (paper-accurate)
# -------------------------------------------------

def get_blip2_model(device):
    model, vis_processors, txt_processors = load_model_and_preprocess(
        name="blip2_t5",
        model_type="pretrain_flant5xl",    # ✔ exactly as paper
        is_eval=True,
        device=device
    )

    # Attach custom generator so model outputs T5 encoder normalized states
    model.generate = MethodType(generate, model)
    model.beam_search = MethodType(beam_search, model)

    return model, vis_processors, txt_processors


# ----------------------- SPLITTING UTILITIES --------------------------

def _split(data, full_batch, split_size):
    if data is None: return [None] * (full_batch // split_size)
    if isinstance(data, torch.Tensor):
        return [data[i:i+split_size] for i in range(0, full_batch, split_size)]
    raise ValueError()


def _split_model_inputs(model_input, split_size, full_batch):
    keys = model_input.keys()
    pieces = []

    for idx in range(0, full_batch, split_size):
        small_input = {k: _split(model_input[k], full_batch, split_size)[idx // split_size] for k in keys}
        pieces.append(type(model_input)(**small_input))

    return pieces


# ----------------------- BEAM SEARCH PATCH ---------------------------

def beam_search(self, input_ids, beam_scorer, **model_kwargs):
    bs = len(beam_scorer._beam_hyps)
    num_beams = beam_scorer.num_beams
    full = bs * num_beams

    # Prepare T5 inputs
    model_input = self.prepare_inputs_for_generation(input_ids, **model_kwargs)

    small_batches = _split_model_inputs(model_input, bs, full)

    outputs = []
    for sb in small_batches:
        out = self(**sb, return_dict=True)
        outputs.append(out)

    return outputs


# ---------------------- CUSTOM GENERATE FUNCTION -----------------------

@torch.no_grad()
def generate(self, samples, num_beams=5):
    """
    Returns the FINAL LAYER NORM output of T5 encoder
    (this is the semantic embedding used in Exp-CLIP)
    """
    image = samples["image"]
    tokens = samples["tokens"]

    # Forward image → vision tower
    image_embeds = self.ln_vision(self.visual_encoder(image)).float()
    image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(image.device)

    # Q-Former → hidden states
    query_tokens = self.query_tokens.expand(image_embeds.shape[0], -1, -1)
    query_out = self.Qformer.bert(
        query_embeds=query_tokens,
        encoder_hidden_states=image_embeds,
        encoder_attention_mask=image_atts,
        return_dict=True
    )

    # Project QFormer outputs into T5 space
    inputs_t5 = self.t5_proj(query_out.last_hidden_state)
    attn_t5 = torch.ones(inputs_t5.size()[:-1], dtype=torch.long).to(image.device)

    # Prepare T5 input tokens
    encoder_att = torch.cat([attn_t5, tokens.attention_mask], dim=1)
    input_embeds = torch.cat([inputs_t5, self.t5_model.encoder.embed_tokens(tokens.input_ids)], dim=1)

    # Capture final encoder layer normalized output
    outputs = []
    def hook_fn(module, inp, out):
        outputs.append(out)

    hook = self.t5_model.encoder.final_layer_norm.register_forward_hook(hook_fn)
    _ = self.t5_model.encoder(inputs_embeds=input_embeds, attention_mask=encoder_att, return_dict=True)
    hook.remove()

    assert len(outputs) == 1
    return outputs[0]  # ✔ semantic embedding
