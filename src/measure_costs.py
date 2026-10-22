"""Exclusive post-fit same-hardware latency: fixed first replicate, all5 folds."""
from common import *
from pair_io import restore,environment
import time

def bench(m,x):
    answer={}
    for bs in [1,64]:
        a=tf.convert_to_tensor(x[:bs]);fn=tf.function(lambda z:m(z,training=False),input_signature=[tf.TensorSpec((bs,64,64,1),tf.float32)])
        for _ in range(10):fn(a).numpy()
        blocks=[]
        for block in range(3):
            values=[]
            for j in range(50):
                t=time.perf_counter_ns();fn(a).numpy();values.append((time.perf_counter_ns()-t)/1e6)
            blocks.append(values)
        v=np.array(blocks);answer[str(bs)]={'median_batch_ms':float(np.median(v)),'p95_batch_ms':float(np.quantile(v,.95)),'median_ms_per_image':float(np.median(v)/bs),'raw_batch_ms':v.tolist(),'warmups':10,'timed_calls':150}
    return answer

def run():
    assert json.loads((ROOT/'provenance/replication_completion.json').read_text())['status']=='complete'
    x,y,fold,s=load_data();records=[];env=environment()
    for k in range(5):
        ids=get_indices(k)['test'];core,_=load_core(k)
        base={'arm':'C','fold':k,'representative_base_seed':'saved_CNN','stored_params':core.count_params(),'raw_weight_bytes':int(sum(v.numpy().nbytes for v in core.weights)),'active_branch_params':0,'latency':bench(core,x[ids])};records.append(base)
        for arm in ['H1','A1']:
            path=ROOT/'results/seed1042'/f'fold{k}'/arm;s=json.loads((path/'status.json').read_text());m=restore(k,1042+k,arm,path/'branch_weights.npz',s['full_final_weights_sha256'])
            records.append({'arm':arm,'fold':k,'representative_base_seed':1042,'stored_params':m.count_params(),'active_branch_params':s['active_branch_params'],'raw_weight_bytes':int(sum(v.numpy().nbytes for v in m.weights)),'branch_weight_bytes':(path/'branch_weights.npz').stat().st_size,'shared_CNN_weight_bytes':(ROOT/'controls'/f'fold{k}/restored_model_weights.npz').stat().st_size,'latency':bench(m,x[ids])})
        print(json.dumps({'matched_latency_fold_complete':k}),flush=True)
    assert environment()==env
    write_json(ROOT/'analysis/measured_costs.json',{'environment':env,'scope':'same current runtime after all fits; first predeclared seed1042 all5 folds, common architecture representative; no best-seed selection; preprocessed tensors, model-only','records':records})
if __name__=='__main__':run()
