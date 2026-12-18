"""
A faithful PyTorch re-implementation of the 2022 Keras CNN + Bi-LSTM.

WHY THIS FILE EXISTS
--------------------
The 2022 result (95.21% accuracy) was produced by a Keras model that was never
saved. To find out what that *architecture* scores when the train/test split is
fixed, the architecture has to be rebuilt. If I instead compared the 2022 number
against some other model, any difference could be blamed on the change of model
rather than on the change of split, and the comparison would prove nothing.

So this file has one job: be the same model. Everything in it is chosen to match
the original Keras graph, including the parts that are arguably mistakes. Where
Keras and PyTorch disagree on a default, the Keras default wins and there is a
comment saying so. Deviations are listed at the bottom of this docstring.

The original definition, copied verbatim from Code/FR_MI_Localization.ipynb
(cell 6), is reproduced in ORIGINAL_KERAS_SOURCE below so that a reader can
check this port against it without opening the notebook.

WHAT THE ARCHITECTURE ACTUALLY COMPUTES, WHICH IS NOT WHAT IT CLAIMS
--------------------------------------------------------------------
Read the original carefully before trusting its description. Every Conv1D uses
kernel_size=1 and every MaxPooling1D uses pool_size=1.

  * A width-1 kernel looks at ONE position at a time. It never sees a
    neighbouring position, so it cannot combine two features. Stacking eight of
    them changes nothing about that: the stack is a position-wise multi-layer
    perceptron applied independently to each of the 36 feature slots, with the
    same weights at every slot.
  * MaxPooling1D(pool_size=1) takes the maximum of one element, which is that
    element. All four pooling layers are no-ops. They are kept here, as
    nn.Identity, because removing them would make this a different file from the
    one being reproduced, and because their presence is part of the finding.

The 2022 report describes the convolutional stack as extracting "spatial
features". With a width-1 kernel over a single input channel it cannot. The
first operation in the whole network that mixes information across the 36
features is the first Bi-LSTM, which reads the 36 slots as a sequence. The
final Flatten + Dense also mixes them.

This matters for reading the results, not just for tidiness: it means the
network's capacity to *localise* an infarction rests entirely on the recurrent
stack and the dense head. It does not mean the conv stack is useless. A
position-wise MLP is a learned per-feature transform, which is a real thing to
have, just not the thing the report said it was.

INPUT LAYOUT, AND THE ONE PLACE THE TWO FRAMEWORKS DISAGREE
------------------------------------------------------------
Keras Conv1D is channels-LAST: input_shape=(36, 1) means 36 positions, 1
channel. PyTorch Conv1d is channels-FIRST: (batch, 1, 36). The tensors are
transposed relative to each other but describe the same thing. forward() takes
(batch, 36, 1) so that callers can hand it arrays shaped exactly like the
committed XTrain.npy, and transposes internally.

The ORDER of the 36 features is part of the model, because the Bi-LSTM reads
them as a sequence. Feeding the same 36 numbers in a different order gives a
different model. Both feature sets used in this project are ordered
Q_Amp x 12 leads, then T_Amp x 12 leads, then ST x 12 leads, which is the 2022
order. build_features.py asserts this rather than assuming it.

KNOWN DEVIATIONS FROM THE KERAS ORIGINAL
-----------------------------------------
These are the differences I could not remove. They are listed so that a reader
can judge them rather than discover them.

 1. cuDNN vs CPU kernels compute LSTMs in a different order, so results are not
    bitwise reproducible against the 2022 run even with identical weights. This
    is why the control arm (train on the committed leaky arrays, expect ~95%)
    exists: it is how we check the port is faithful in the only way available.
 2. The 2022 run used an unknown TensorFlow version and an unknown seed. Neither
    was recorded. Seeds here are fixed and reported.
 3. Keras l2(0.01) adds 0.01 * sum(w^2) to the LOSS. PyTorch's Adam
    weight_decay is not the same operation. The penalty is therefore applied
    explicitly in the training loop, not through the optimizer, and only to the
    two Dense(256) layers (kernel AND bias), which is where the original put it.
    See l2_penalty() below.
 4. Keras BatchNormalization defaults are momentum=0.99, epsilon=1e-3. PyTorch
    defaults are momentum=0.1, eps=1e-5, and PyTorch's "momentum" is the weight
    on the NEW batch statistic while Keras's is the weight on the RUNNING one.
    Keras momentum 0.99 therefore corresponds to PyTorch momentum 0.01. Set
    explicitly below.
 5. Keras Adam uses epsilon=1e-7; PyTorch uses 1e-8. Set explicitly.
 6. Initialisers differ. Keras Conv1D/Dense use glorot_uniform; PyTorch uses a
    kaiming variant. Keras LSTM uses glorot_uniform for the input kernel,
    orthogonal for the recurrent kernel, and zeros for the bias with
    unit_forget_bias=True (the forget-gate bias chunk set to 1). All of that is
    reproduced in _init_like_keras().
"""

ORIGINAL_KERAS_SOURCE = """
reg2 = l2(0.01)  # L2 regularizer

model = Sequential()
model.add(Conv1D(filters=128,kernel_size=1, activation="relu", input_shape = (36, 1)))
model.add(Conv1D(filters=128,kernel_size=1, activation="relu"))
model.add(MaxPooling1D(pool_size=1))
model.add(Dropout(0.1))
model.add(Conv1D(filters=128, kernel_size=1, activation="relu"))
model.add(Conv1D(filters=128, kernel_size=1, activation="relu"))
model.add(MaxPooling1D(pool_size=1))
model.add(Dropout(0.1))
model.add(Conv1D(filters=256, kernel_size=1, activation="relu"))
model.add(Conv1D(filters=256, kernel_size=1, activation="relu"))
model.add(MaxPooling1D(pool_size=1))
model.add(Dropout(0.1))
model.add(Conv1D(filters=256, kernel_size=1, activation="relu"))
model.add(Conv1D(filters=256, kernel_size=1, activation="relu"))
model.add(MaxPooling1D(pool_size = 1))
model.add(Dropout(0.1))
model.add(Bidirectional(LSTM(256, return_sequences=True)))
model.add(Dropout(0.1))
model.add(Bidirectional(LSTM(128, return_sequences=True)))
model.add(Dropout(0.1))
model.add(Bidirectional(LSTM(128, return_sequences=True)))
model.add(Dropout(0.1))
model.add(Flatten())
model.add(Dense(units=256,activation="relu", kernel_regularizer = reg2, bias_regularizer = reg2))
model.add(BatchNormalization())
model.add(Dropout(0.2))
model.add(Dense(units=256,activation="relu", kernel_regularizer = reg2, bias_regularizer = reg2))
model.add(BatchNormalization())
model.add(Dropout(0.2))
model.add(Dense(units=10, activation="softmax"))

model.compile(optimizer = Adam(learning_rate = 0.0001),
              loss = 'sparse_categorical_crossentropy', metrics = ['accuracy'])
history = model.fit(x = X_train, y = y_train, validation_data=(X_test, y_test),
                    batch_size = 128, epochs = 70)
"""

import math

import torch
import torch.nn as nn

# The 2022 hyper-parameters, kept in one place so that every arm uses the same
# ones and a reader can see them without reading the training loop.
N_FEATURES = 36
N_CLASSES = 10
LEARNING_RATE = 1e-4
BATCH_SIZE = 128
EPOCHS = 70
ADAM_EPS = 1e-7        # Keras default; PyTorch's is 1e-8
BN_MOMENTUM = 0.01     # Keras momentum=0.99 expressed the PyTorch way
BN_EPS = 1e-3          # Keras default; PyTorch's is 1e-5
L2 = 0.01              # applied to the two Dense(256) layers only


def _glorot_uniform_(tensor, fan_in, fan_out):
    """Keras glorot_uniform: U(-limit, limit) with limit = sqrt(6/(fan_in+fan_out))."""
    limit = math.sqrt(6.0 / (fan_in + fan_out))
    with torch.no_grad():
        tensor.uniform_(-limit, limit)


class Keras2022Net(nn.Module):
    """The 2022 network. See the module docstring for what it does and does not do.

    forward() expects (batch, 36, 1) to match the committed arrays, and returns
    raw LOGITS, not probabilities. The original ended in a softmax activation
    paired with sparse_categorical_crossentropy; in PyTorch the equivalent is
    logits paired with nn.CrossEntropyLoss, which applies log-softmax itself.
    Returning logits and letting the loss do the softmax is the numerically
    stable spelling of the same model. Call softmax explicitly when you want
    probabilities to store.
    """

    def __init__(self):
        super().__init__()

        # ---- Convolutional stack -------------------------------------------
        # Every kernel is width 1. See the docstring: these do not mix features.
        # Written out one layer at a time, in the original's order, so that the
        # file can be diffed against ORIGINAL_KERAS_SOURCE by eye.
        self.conv = nn.Sequential(
            nn.Conv1d(1, 128, kernel_size=1), nn.ReLU(),
            nn.Conv1d(128, 128, kernel_size=1), nn.ReLU(),
            nn.Identity(),            # MaxPooling1D(pool_size=1) is a no-op
            nn.Dropout(0.1),
            nn.Conv1d(128, 128, kernel_size=1), nn.ReLU(),
            nn.Conv1d(128, 128, kernel_size=1), nn.ReLU(),
            nn.Identity(),            # no-op
            nn.Dropout(0.1),
            nn.Conv1d(128, 256, kernel_size=1), nn.ReLU(),
            nn.Conv1d(256, 256, kernel_size=1), nn.ReLU(),
            nn.Identity(),            # no-op
            nn.Dropout(0.1),
            nn.Conv1d(256, 256, kernel_size=1), nn.ReLU(),
            nn.Conv1d(256, 256, kernel_size=1), nn.ReLU(),
            nn.Identity(),            # no-op
            nn.Dropout(0.1),
        )

        # ---- Recurrent stack -----------------------------------------------
        # The first operation in the network that combines different features.
        # All three return full sequences (return_sequences=True), so the output
        # stays (batch, 36, 2*hidden) and the Flatten below sees 36 * 256.
        # Dropout sits BETWEEN the layers, as in the original, which is why these
        # are three separate nn.LSTM objects rather than one num_layers=3 LSTM:
        # PyTorch's internal `dropout` argument would not reproduce the same
        # placement, and a single stacked LSTM cannot have Dropout modules
        # interleaved.
        self.lstm1 = nn.LSTM(256, 256, batch_first=True, bidirectional=True)
        self.drop1 = nn.Dropout(0.1)
        self.lstm2 = nn.LSTM(512, 128, batch_first=True, bidirectional=True)
        self.drop2 = nn.Dropout(0.1)
        self.lstm3 = nn.LSTM(256, 128, batch_first=True, bidirectional=True)
        self.drop3 = nn.Dropout(0.1)

        # ---- Dense head ------------------------------------------------------
        # Flatten gives 36 positions * 256 channels = 9216 inputs. Note the
        # ordering: Keras applies the ReLU inside Dense, THEN BatchNormalization,
        # THEN Dropout. Normalising after the activation rather than before it is
        # unusual, and it is what the original did, so it is what happens here.
        self.fc1 = nn.Linear(N_FEATURES * 256, 256)
        self.bn1 = nn.BatchNorm1d(256, eps=BN_EPS, momentum=BN_MOMENTUM)
        self.dropf1 = nn.Dropout(0.2)
        self.fc2 = nn.Linear(256, 256)
        self.bn2 = nn.BatchNorm1d(256, eps=BN_EPS, momentum=BN_MOMENTUM)
        self.dropf2 = nn.Dropout(0.2)
        self.out = nn.Linear(256, N_CLASSES)

        self._init_like_keras()

    def _init_like_keras(self):
        """Reproduce Keras's initialisers. PyTorch's defaults are different.

        Getting this wrong would not be visible as an error. It would show up as
        a slightly different accuracy, which is exactly the quantity under
        discussion, so it is worth the thirty lines.
        """
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                # Keras Conv1D: glorot_uniform kernel, zero bias.
                fan_in = m.in_channels * m.kernel_size[0]
                fan_out = m.out_channels * m.kernel_size[0]
                _glorot_uniform_(m.weight, fan_in, fan_out)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                # Keras Dense: glorot_uniform kernel, zero bias.
                _glorot_uniform_(m.weight, m.in_features, m.out_features)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LSTM):
                for name, p in m.named_parameters():
                    if name.startswith("weight_ih"):
                        # Keras LSTM input kernel: glorot_uniform.
                        # PyTorch packs the four gates into one tensor of
                        # shape (4*hidden, input), which is the same fan as
                        # Keras's (input, 4*hidden), so the limit matches.
                        _glorot_uniform_(p, p.shape[1], p.shape[0])
                    elif name.startswith("weight_hh"):
                        # Keras recurrent kernel: orthogonal, applied per gate.
                        hidden = p.shape[1]
                        with torch.no_grad():
                            for g in range(4):
                                nn.init.orthogonal_(p[g * hidden:(g + 1) * hidden])
                    elif name.startswith("bias"):
                        # Keras: zeros, but with unit_forget_bias=True.
                        # PyTorch gate order is i, f, g, o, so the forget chunk
                        # is the second quarter. PyTorch keeps two bias vectors
                        # (ih and hh) where Keras keeps one, and their sum is
                        # what acts, so set the forget chunk to 1 on bias_ih
                        # only and leave bias_hh at zero. That makes the
                        # effective forget bias 1, matching Keras.
                        hidden = p.shape[0] // 4
                        with torch.no_grad():
                            p.zero_()
                            if name.startswith("bias_ih"):
                                p[hidden:2 * hidden].fill_(1.0)

    def forward(self, x):
        # x arrives as (batch, 36, 1) to match the committed arrays.
        # Conv1d wants (batch, channels, length), so move the channel axis.
        x = x.transpose(1, 2)              # -> (batch, 1, 36)
        x = self.conv(x)                   # -> (batch, 256, 36)
        x = x.transpose(1, 2)              # -> (batch, 36, 256) for the LSTMs

        x, _ = self.lstm1(x); x = self.drop1(x)
        x, _ = self.lstm2(x); x = self.drop2(x)
        x, _ = self.lstm3(x); x = self.drop3(x)

        x = x.flatten(1)                   # -> (batch, 36*256)
        x = self.dropf1(self.bn1(torch.relu(self.fc1(x))))
        x = self.dropf2(self.bn2(torch.relu(self.fc2(x))))
        return self.out(x)                 # logits

    def l2_penalty(self):
        """The Keras l2(0.01) term, as a scalar to add to the loss.

        Keras's kernel_regularizer/bias_regularizer add `L2 * sum(w**2)` to the
        objective. It was attached to the two Dense(256) layers only, covering
        both their kernels and their biases, and to nothing else. Adam's
        weight_decay would apply a different penalty to every parameter in the
        model, so it is not used.

        Worth knowing before reading the training curves: this term is large.
        fc1 holds 9216*256 weights, and glorot_uniform initialises them with
        limit sqrt(6/9472) = 0.0252, so sum(w**2) starts near 500 and the
        penalty near 5. With fc2 the total is about 7.5, against a
        cross-entropy of ln(10) = 2.30 at chance. So at initialisation roughly
        three quarters of the objective is the penalty, and the first epochs are
        mostly spent shrinking the dense head rather than fitting the data.
        That is what l2(0.01) on a layer this wide does. It is a property of the
        2022 design, reproduced here deliberately, not an artefact of the port.
        """
        return L2 * sum((p ** 2).sum() for p in
                        [self.fc1.weight, self.fc1.bias, self.fc2.weight, self.fc2.bias])


def make_optimizer(model):
    """Adam exactly as the original compiled it, minus the weight decay.

    weight_decay stays at 0 because the L2 term is added to the loss by hand in
    the training loop. Putting it in both places would double it.
    """
    return torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, eps=ADAM_EPS)


if __name__ == "__main__":
    # A self-check, so that running this file proves the port at least builds,
    # has the shape the original had, and is wired the way the docstring says.
    torch.manual_seed(0)
    net = Keras2022Net()
    n_params = sum(p.numel() for p in net.parameters())
    print(f"parameters: {n_params:,}")

    net.eval()
    with torch.no_grad():
        y = net(torch.zeros(4, N_FEATURES, 1))
    print(f"output shape for a batch of 4: {tuple(y.shape)}  (expect (4, 10))")

    # Demonstrate the kernel_size=1 claim rather than only asserting it:
    # permuting the 36 input positions must leave the CONV stack's output
    # permuted the same way, which is only true if no position sees another.
    with torch.no_grad():
        x = torch.randn(2, N_FEATURES, 1)
        perm = torch.randperm(N_FEATURES)
        a = net.conv(x.transpose(1, 2)).transpose(1, 2)
        b = net.conv(x[:, perm, :].transpose(1, 2)).transpose(1, 2)
        same = torch.allclose(a[:, perm, :], b, atol=1e-6)
    print(f"conv stack is position-wise (permutation-equivariant): {same}  (expect True)")
