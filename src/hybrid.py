"""Frozen spatial CNN with a gated compact attention correction.

The no_attention arm retains identical initialization and parameter storage,
but multiplies every self-attention update by zero during fitting/inference.
No convolutional weights, BatchNorm state, or original classifier is updated.
"""
from common import *
from cnn_reference import CropFreeTranslation
L=tf.keras.layers

class Hybrid(tf.keras.Model):
    def __init__(self,fold,attention_enabled=True,seed=None):
        super().__init__(name='gated_local_global')
        seed=42+fold if seed is None else int(seed)
        core,_=load_core(fold)
        self.features=tf.keras.Model(core.inputs,[core.layers[11].output,core.layers[-2].output],name='frozen_CNN_features')
        self.features.trainable=False
        self.original_head=core.layers[-1];self.original_head.trainable=False
        tf.keras.utils.set_random_seed(seed)
        self.attention_enabled=attention_enabled
        self.augmentation=CropFreeTranslation(2,10000+seed)
        self.projection=L.Dense(64,name='token_projection')
        self.position=self.add_weight(name='position',shape=(1,64,64),initializer=tf.keras.initializers.RandomNormal(stddev=.02))
        self.ln1=L.LayerNormalization(epsilon=1e-6,name='attention_norm')
        self.attention=L.MultiHeadAttention(4,16,dropout=.1,name='self_attention')
        self.ln2=L.LayerNormalization(epsilon=1e-6,name='ffn_norm')
        self.ff1=L.Dense(128,activation='gelu',name='ffn_expand')
        self.drop1=L.Dropout(.1,seed=20000+seed)
        self.ff2=L.Dense(64,name='ffn_contract')
        self.finalnorm=L.LayerNormalization(epsilon=1e-6)
        self.pool=L.AveragePooling2D(2)
        self.hidden=L.Dense(64,activation='gelu',kernel_regularizer=tf.keras.regularizers.L2(1e-4))
        self.drop2=L.Dropout(.2,seed=30000+seed)
        self.correction=L.Dense(3,kernel_initializer=tf.keras.initializers.RandomNormal(stddev=.01),bias_initializer='zeros',name='correction_logits')
        self.gate_logit=self.add_weight(name='gate_logit',shape=(),initializer=tf.keras.initializers.Constant(np.log(.1/.9)))

    def call(self,x,training=False,gate_off=False,attention_off=False):
        x=self.augmentation(x,training=training)
        fmap,fc=self.features(x,training=False)
        base=self.original_head(fc)
        tokens=self.projection(tf.reshape(fmap,(-1,64,128)))+self.position
        norm=self.ln1(tokens)
        attended=self.attention(norm,norm,training=training)
        scale=0. if (attention_off or not self.attention_enabled) else 1.
        tokens=tokens+scale*attended
        h=self.ff2(self.drop1(self.ff1(self.ln2(tokens)),training=training))
        tokens=self.finalnorm(tokens+h)
        spatial=self.pool(tf.reshape(tokens,(-1,8,8,64)))
        h=self.hidden(tf.reshape(spatial,(-1,1024)))
        delta=self.correction(self.drop2(h,training=training))
        if gate_off:return base
        logits=tf.linalg.matmul(fc,self.original_head.kernel)+self.original_head.bias
        return tf.nn.softmax(logits+tf.sigmoid(self.gate_logit)*delta)

    def frozen_sha(self):
        return hashlib.sha256(b''.join(a.numpy().tobytes() for a in self.features.weights+self.original_head.weights)).hexdigest()

def build(fold,attention_enabled=True,seed=None):
    m=Hybrid(fold,attention_enabled,seed);m(tf.zeros((1,64,64,1)))
    m.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=.001,clipnorm=1.),loss='sparse_categorical_crossentropy',metrics=['accuracy'])
    return m
