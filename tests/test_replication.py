import sys,unittest,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from common import *
from hybrid import build
from pair_io import restore,save_branch,bn_sha
class ReplicationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        x,y,f,s=load_data();cls.x=x[get_indices(0)['fit'][:16]];cls.y=y[get_indices(0)['fit'][:16]]
    def test_common_initialization_and_new_seed(self):
        a=build(0,True,1042);b=build(0,False,1042);c=build(0,True,2042)
        self.assertEqual(weight_sha(a),weight_sha(b));self.assertNotEqual(weight_sha(a),weight_sha(c));self.assertEqual(a.frozen_sha(),c.frozen_sha())
    def test_matched_crop_free_augmentation(self):
        a=build(0,True,1042);b=build(0,False,1042)
        aa=a.augmentation(self.x,training=True).numpy();bb=b.augmentation(self.x,training=True).numpy()
        np.testing.assert_array_equal(aa,bb)
        for x,z in zip(self.x,aa):np.testing.assert_array_equal(np.sort(x.ravel()),np.sort(z.ravel()))
        np.testing.assert_array_equal(a.augmentation(self.x,training=False),self.x)
    def test_disabled_attention_is_invariant_to_its_weights(self):
        a=build(0,False,1042);before=a(self.x,training=False).numpy()
        a.attention.set_weights([np.ones_like(v)*.25 for v in a.attention.get_weights()]);after=a(self.x,training=False).numpy()
        np.testing.assert_array_equal(before,after)
    def test_compact_checkpoint_after_update(self):
        a=build(0,True,1042);bn=bn_sha(a);cnn=a.frozen_sha()
        with tf.GradientTape() as tape:loss=tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(self.y,a(self.x,training=True)))+tf.add_n(a.losses)
        grads=tape.gradient(loss,a.trainable_weights);a.optimizer.apply_gradients(zip(grads,a.trainable_weights))
        self.assertEqual(bn,bn_sha(a));self.assertEqual(cnn,a.frozen_sha());expected=a(self.x,training=False).numpy()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'branch.npz';saved=save_branch(a,p);fresh=restore(0,1042,'H1',p,saved['full_weight_sha256'])
            np.testing.assert_array_equal(expected,fresh(self.x,training=False).numpy())
    def test_fixed_protocol_and_param_counts(self):
        c=json.loads((ROOT/'protocol.json').read_text());self.assertEqual(c['replicate_base_seeds'],[1042,2042,3042,4042,5042]);self.assertEqual(c['expected_new_fits'],50)
        a=build(0,True,1042);self.assertEqual(a.count_params(),878375);self.assertEqual(sum(int(np.prod(v.shape)) for v in a.trainable_weights),111748)
        self.assertFalse(a.features.trainable);self.assertFalse(a.original_head.trainable)
if __name__=='__main__':unittest.main()
