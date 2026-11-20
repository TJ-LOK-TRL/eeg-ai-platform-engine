"""

IFeatureExtractor(ABC)
    BaseNN(nn.Module, BaseSignalModel[T], IFeatureExtractor, ABC)
    IEncoder(IFeatureExtractor)
        IModel(IEncoder, IPredictable)
        BaseEncoder(BaseSignalModel[H], IEncoder, ABC)
        BaseEncoderWrapper(IEncoder)

BaseSignalModel(ABC, Generic[T_HP])
    BaseEncoder(BaseSignalModel[H], IEncoder, ABC)
    BaseNN(nn.Module, BaseSignalModel[T], IFeatureExtractor, ABC)

IModel(IEncoder, IPredictable)
    EncoderClassifierWrapper(BaseEncoderWrapper, IModel)
    NNWrapper(IModel)

IClassifier(BaseEstimator, ABC)
IPredictable(ABC) 


"""