import numpy as np


class NeuralNetwork:

    def __init__( self,input_size=784, hidden_sizes=(128, 64),output_size=24, seed=None ):
        if not isinstance( input_size, int ) or input_size <= 0:
            raise ValueError("input_size must be a positive integer." )
        if not isinstance(output_size, int) or output_size <=0:
            raise ValueError("output_size must be a positive integer." )
        if not isinstance(hidden_sizes, (list, tuple)):
            raise ValueError("hidden_sizes must be a list or tuple, e.g. [128, 64].")
        for size in hidden_sizes:
            if not isinstance(size, int ) or isinstance(size, bool) or size<= 0:
                raise ValueError("Every hidden layer size must be a positive integer.")
              
        self.input_size= input_size
        self.hidden_sizes= list(hidden_sizes)        
        self.output_size =output_size
        self.layer_sizes = [input_size]+ self.hidden_sizes + [output_size]          
        self.num_layers = len(self.layer_sizes) - 1 
        rng = np.random.default_rng(seed)  
        self.weights =[] 
        self.biases = []           
        for l in range(self.num_layer s ):
            n_in = self.layer_sizes[l]
            n_out = self.layer_sizes[l + 1]
            std = np.sqrt(2.0 /(n_in + n_out))
            self.weights.append(rng.normal(0.0, std, size=(n_in, n_out)))        
            self.biases.append(np.zeros((1, n_out)))  
    @staticmethod
    def _sigmoid(z):
        z = np.clip( z, -500, 500)
        return 1.0 / ( 1.0 + np.exp(-z))

    @staticmethod
    def _softmax(z):
        shifted= z -np.max(z, axis=1,keepdims=True)
        exps =np.exp(shifted)
        return exps / np.sum(exps, axis=1, keepdims=True )
      
    def forward(self, X):
        X= np.asarray(X,dtype=float)
        if X.ndim != 2 or X.shape[1] != self.input_size:
            raise ValueError(f"X must have shape (batch_size, {self.input_size}), got {X.shape}.")
        A = [X]
        Z = []
        for l in range(self.num_layers):
            z = A[l] @ self.weights[l] + self.biases[l]
            Z.append(z)
            if l < self.num_layers - 1:
                A.append(self._sigmoid(z))
            else:
                A.append(self._softmax(z))
        probs =A[-1]
        cache ={"A": A, "Z": Z}
        return probs, cache
    def compute_loss(self, probs, y):
        probs =np.asarray(probs, dtype=float)
        y =np.asarray(y)

        if probs.ndim != 2 or probs.shape[1] != self.output_size:      
            raise ValueError(f"probs must have shape (batch_size, {self.output_size}).")
        if y.shape != (probs.shape[0],):
            raise ValueError(f"y must have shape ({probs.shape[0]},), got {y.shape}.")           
        if not np.issubdtype(y.dtype, np.integer):
            raise ValueError("y must contain integer class labels.")
        if y.min() < 0 or y.max() >= self.output_size:
            raise ValueError(f"Labels must be in 0..{self.output_size - 1}.")          

        eps =1e-12
        safe_probs= np.clip(probs, eps, 1.0)                
        correct_probs= safe_probs[np.arange(len(y)), y]      
        return float(-np.mean(np.log(correct_probs)))

