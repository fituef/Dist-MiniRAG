from google.protobuf import descriptor_pb2 as d, descriptor_pool, message_factory
f=d.FileDescriptorProto(name='dist_minirag.proto',package='distminirag',syntax='proto3')
for name,fields in [('Empty',[]),('SearchRequest',[('query_id',9),('query_text',9),('query_vector',2,True),('query_entities',9,True),('top_k',5),('use_graph',8),('bonus_hop1',2),('bonus_hop2',2),('prune_hubs',8)]),('ScoredPassage',[('chunk_id',9),('score',2),('text',9),('worker_id',5),('is_replica',8)]),('SearchResponse',[('worker_id',5),('passages',11,True,'.distminirag.ScoredPassage'),('local_search_ms',2)]),('WorkerStats',[('worker_id',5),('num_primary_passages',5),('num_replicas',5),('num_entities',5),('index_bytes',2)])]:
 m=f.message_type.add(name=name)
 for i,v in enumerate(fields,1):
  x=m.field.add(name=v[0],number=i,type=v[1],label=3 if len(v)>2 and v[2] else 1)
  if len(v)>3:x.type_name=v[3]
s=f.service.add(name='StorageWorker')
for n,a,b in [('LocalSearch','SearchRequest','SearchResponse'),('HealthCheck','Empty','WorkerStats')]:s.method.add(name=n,input_type='.distminirag.'+a,output_type='.distminirag.'+b)
DESCRIPTOR=descriptor_pool.Default().AddSerializedFile(f.SerializeToString())
for n,v in DESCRIPTOR.message_types_by_name.items():globals()[n]=message_factory.GetMessageClass(v)
