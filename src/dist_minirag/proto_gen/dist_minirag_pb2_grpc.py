import grpc
import dist_minirag_pb2 as p
class StorageWorkerStub:
 def __init__(self,ch):
  self.LocalSearch=ch.unary_unary('/distminirag.StorageWorker/LocalSearch',request_serializer=p.SearchRequest.SerializeToString,response_deserializer=p.SearchResponse.FromString)
  self.HealthCheck=ch.unary_unary('/distminirag.StorageWorker/HealthCheck',request_serializer=p.Empty.SerializeToString,response_deserializer=p.WorkerStats.FromString)
class StorageWorkerServicer:pass
def add_StorageWorkerServicer_to_server(s,server):
 server.add_generic_rpc_handlers((grpc.method_handlers_generic_handler('distminirag.StorageWorker',{'LocalSearch':grpc.unary_unary_rpc_method_handler(s.LocalSearch,request_deserializer=p.SearchRequest.FromString,response_serializer=p.SearchResponse.SerializeToString),'HealthCheck':grpc.unary_unary_rpc_method_handler(s.HealthCheck,request_deserializer=p.Empty.FromString,response_serializer=p.WorkerStats.SerializeToString)}),))
