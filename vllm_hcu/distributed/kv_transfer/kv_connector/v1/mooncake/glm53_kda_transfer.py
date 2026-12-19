from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class KDAStateLayout:
    version: int
    conv_layout: str
    heads: int
    head_dim: int
    conv_width: int
    conv_dtype: str
    recurrent_dtype: str

    def validate(self):
        if type(self.version) is not int or self.version != 1:
            raise ValueError("unsupported GLM53 KDA transfer layout version")
        if self.conv_layout not in ("SD", "DS"):
            raise ValueError("unsupported GLM53 KDA conv layout")
        if any(type(value) is not int or value <= 0 for value in
               (self.heads, self.head_dim, self.conv_width)):
            raise ValueError("GLM53 KDA dimensions must be positive integers")
        if self.conv_dtype != "torch.bfloat16" or self.recurrent_dtype != "torch.float32":
            raise ValueError("GLM53 KDA transfer requires BF16 conv and FP32 recurrent state")

    @property
    def channels(self):
        return self.heads * self.head_dim

    @property
    def conv_bytes(self):
        return 3 * self.channels * self.conv_width * 2

    @property
    def recurrent_bytes(self):
        return self.heads * self.head_dim * self.head_dim * 4

    @property
    def payload_bytes(self):
        return self.conv_bytes + self.recurrent_bytes

    def metadata(self):
        self.validate()
        return asdict(self)


def state_layout(shapes, dtypes, conv_layout):
    if len(shapes) != 2 or len(dtypes) != 2 or len(shapes[1]) != 3:
        raise ValueError("GLM53 KDA transfer requires exactly conv and recurrent states")
    heads, head_dim, other_dim = shapes[1]
    if head_dim != other_dim or len(shapes[0]) != 2:
        raise ValueError("unsupported GLM53 KDA state shape")
    conv_width = shapes[0][0 if conv_layout == "SD" else 1]
    expected = (conv_width, 3 * heads * head_dim)
    if tuple(shapes[0]) != (expected if conv_layout == "SD" else expected[::-1]):
        raise ValueError("GLM53 KDA conv channels do not match recurrent heads")
    result = KDAStateLayout(1, conv_layout, heads, head_dim, conv_width,
                            str(dtypes[0]), str(dtypes[1]))
    result.validate()
    return result.metadata()


def plan_tp2_to_tp1(local_metadata, remote_metadata, *, tp_rank,
                    local_payload, remote_payload):
    return plan_tp_to_tp1(
        local_metadata, remote_metadata, producer_tp_size=2, tp_rank=tp_rank,
        local_payload=local_payload, remote_payload=remote_payload,
    )


def plan_tp_to_tp1(local_metadata, remote_metadata, *, producer_tp_size,
                   tp_rank, local_payload, remote_payload):
    if type(producer_tp_size) is not int or producer_tp_size not in (2, 4):
        raise ValueError("GLM53 KDA producer TP must be 2 or 4")
    try:
        local = KDAStateLayout(**local_metadata)
        remote = KDAStateLayout(**remote_metadata)
    except TypeError as error:
        raise ValueError("invalid GLM53 KDA layout metadata") from error
    local.validate()
    remote.validate()
    if type(tp_rank) is not int or not 0 <= tp_rank < producer_tp_size:
        raise ValueError("GLM53 KDA producer rank is outside its TP group")
    if (remote.heads != producer_tp_size * local.heads or
            remote.head_dim != local.head_dim or
            remote.conv_width != local.conv_width or
            remote.conv_layout != local.conv_layout):
        raise ValueError("GLM53 KDA producer to TP1 state layouts are incompatible")
    if local_payload != local.payload_bytes or remote_payload != remote.payload_bytes:
        raise ValueError("GLM53 KDA state content size does not match its layout")
    segments = []
    for component in range(3):
        if local.conv_layout == "SD":
            for row in range(local.conv_width):
                source = (row * 3 + component) * local.channels * 2
                destination = ((row * 3 + component) * remote.channels
                               + tp_rank * local.channels) * 2
                segments.append((source, destination, local.channels * 2))
        else:
            source = component * local.channels * local.conv_width * 2
            destination = (component * remote.channels + tp_rank * local.channels) * local.conv_width * 2
            segments.append((source, destination, local.channels * local.conv_width * 2))
    segments.append((local.conv_bytes,
                     remote.conv_bytes + tp_rank * local.recurrent_bytes,
                     local.recurrent_bytes))
    if any(source < 0 or destination < 0 or length <= 0 or
           source + length > local_payload or destination + length > remote_payload
           for source, destination, length in segments):
        raise ValueError("GLM53 KDA transfer segment exceeds state content")
    return segments


def plan_attention_blocks(local_blocks, remote_blocks, *, local_ratio,
                          remote_ratio, kernel_block_size, prefill_tokens):
    for value in (local_ratio, remote_ratio, kernel_block_size, prefill_tokens):
        if type(value) is not int or value <= 0:
            raise ValueError("GLM53 attention transfer requires positive page geometry and token count")
    local_pages = (prefill_tokens + local_ratio * kernel_block_size - 1) // (local_ratio * kernel_block_size)
    remote_pages = (prefill_tokens + remote_ratio * kernel_block_size - 1) // (remote_ratio * kernel_block_size)
    if len(local_blocks) < local_pages or len(remote_blocks) > remote_pages:
        raise ValueError("GLM53 attention block tables do not cover the prefill token boundary")
    if any(type(block) is not int or block <= 0 for block in (*local_blocks, *remote_blocks)):
        raise ValueError("GLM53 attention transfer requires allocated non-null page IDs")
    begin = (remote_pages - len(remote_blocks)) * remote_ratio
    end = (prefill_tokens + kernel_block_size - 1) // kernel_block_size
    source = [block * local_ratio + offset
              for block in local_blocks[:local_pages] for offset in range(local_ratio)]
    destination = [block * remote_ratio + offset
                   for block in remote_blocks for offset in range(remote_ratio)]
    return source[begin:end], destination[:max(0, end - begin)]
