import numpy as np
from copy import deepcopy
from Layers.Base import BaseLayer
from Layers.FullyConnected import FullyConnected
from Layers.TanH import TanH
from Layers.Sigmoid import Sigmoid

class RNN(BaseLayer):

    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.trainable = True

        self.hidden_state = np.zeros(self.hidden_size)
        self._memorize = False

        # Layer composition: [input+hidden -> hidden] -> activation -> [hidden -> output] -> activation
        self.layers = [
            FullyConnected(self.input_size + self.hidden_size, self.hidden_size),
            TanH(),
            FullyConnected(self.hidden_size, self.output_size),
            Sigmoid()
        ]

        self._optimizer = None

    @property
    def memorize(self):
        return self._memorize

    @memorize.setter
    def memorize(self, flag):
        self._memorize = bool(flag)

    @property
    def optimizer(self):
        return self._optimizer

    @optimizer.setter
    def optimizer(self, opt):
        self._optimizer = deepcopy(opt)

    def forward(self, input_tensor):
        T = input_tensor.shape[0]
        outputs = np.zeros((T, self.output_size))
        self.states = []

        # Reset hidden state if not memorizing
        if not self._memorize:
            self.hidden_state = np.zeros(self.hidden_size)

        for t in range(T):
            x_t = input_tensor[t]
            # Concatenate input and previous hidden state
            merged = np.hstack((x_t, self.hidden_state))[np.newaxis, :]

            # Layer 0: fully connected to hidden
            h_pre = self.layers[0].forward(merged)
            # Activation
            h_act = self.layers[1].forward(h_pre)
            # Layer 2: fully connected to output
            o_pre = self.layers[2].forward(h_act)
            # Output activation
            y_t = self.layers[3].forward(o_pre)

            self.states.append([
                self.layers[0].input_tensor,
                self.layers[1].activations,
                self.layers[2].input_tensor,
                self.layers[3].activations
            ])
            self.hidden_state = h_act.flatten()
            outputs[t] = y_t

        return outputs

    def backward(self, error_tensor):
        T = error_tensor.shape[0]
        input_grads = np.zeros((T, self.input_size))
        carry_grad = 0  

        grad_w_in_h = np.zeros_like(self.layers[0].weights)
        grad_w_h_out = np.zeros_like(self.layers[2].weights)

        for t in range(T - 1, -1, -1):
            
            in_hidden, act_hidden, in_output, act_output = self.states[t]
            self.layers[3].activations = act_output
            self.layers[2].input_tensor = in_output
            self.layers[1].activations = act_hidden
            self.layers[0].input_tensor = in_hidden

            grad = self.layers[3].backward(error_tensor[t])
            grad = self.layers[2].backward(grad)

            grad += carry_grad

            grad = self.layers[1].backward(grad)
            grad = self.layers[0].backward(grad)

            carry_grad = grad[:, self.input_size:]
            input_grads[t] = grad[0, :self.input_size]

            grad_w_in_h += self.layers[0].gradient_weights
            grad_w_h_out += self.layers[2].gradient_weights

        self.gradient_weights = grad_w_in_h

        if self._optimizer is not None:
            self.layers[2].weights = self._optimizer.calculate_update(
                self.layers[2].weights, grad_w_h_out
            )
            self.layers[0].weights = self._optimizer.calculate_update(
                self.layers[0].weights, grad_w_in_h
            )

        return input_grads

    def calculate_regularization_loss(self):
        loss = 0.0
        for layer in self.layers:
            loss += layer.calculate_regularization_loss()
        return loss

    def initialize(self, weights_initializer, bias_initializer):
        self.layers[0].initialize(weights_initializer, bias_initializer)
        self.layers[2].initialize(weights_initializer, bias_initializer)

    @property
    def weights(self):
        return self.layers[0].weights

    @weights.setter
    def weights(self, w):
        self.layers[0].weights = w

    @property
    def gradient_weights(self):
        return self.layers[0].gradient_weights

    @gradient_weights.setter
    def gradient_weights(self, gw):
        self.layers[0].gradient_weights = gw
