import logging 
from typing import Tuple
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from src.config_loader import AppConfig,ClusterLabelConfig,FeatureConfig,ModelConfig
from src.exceptional import ModelError

log = logging.getLogger(__name__)

# Apply standard scaler 
def scale_features(
        rfm_clean : pd.DataFrame,
        feature_cfg: FeatureConfig,
) -> Tuple[np.ndarray,StandardScaler]:
    """
    Apply standard scaler on clean RFM features without outlier
    """
    log.info("Standard scaling on RFM features")

    X       = rfm_clean[feature_cfg.rfm_columns].values
    scaler  = StandardScaler()
    x_scale = scaler.fit_transform(X)
    return x_scale, scaler

def train_Kmeans(
    X_scale : np.ndarray,
    model_cfg: ModelConfig,
) -> KMeans:
    log.info("Model training start")
    log.info(f"  n_clusters   : {model_cfg.n_clusters}")
    log.info(f"  random_state : {model_cfg.random_state}")
    log.info(f"  n_init       : {model_cfg.n_init}")
    log.info(f"  max_iter     : {model_cfg.max_iter}")
    log.info(f"  algorithm    : {model_cfg.algorithm}")
    
    kmeans = KMeans(
        n_clusters   = model_cfg.n_clusters,
        random_state = model_cfg.random_state,
        n_init       = model_cfg.n_init,
        max_iter     = model_cfg.max_iter,
        algorithm    = model_cfg.algorithm,
    )
    kmeans.fit(X_scale)
    
    log.info(f" Converged in: {kmeans.n_iter_} iterations")
    log.info(f"inertia      : {kmeans.inertia_:.4f}")

    if kmeans.n_iter_ >= model_cfg.max_iter:
        log.warning(f"KMeans reached max_iter ({model_cfg.max_iter}) , without converging")
    
    log.info("  Raw cluster sizes:")
    cluster_ids, counts = np.unique(kmeans.labels_, return_counts=True)
    for cid, cnt in zip(cluster_ids, counts):
        log.info(f"    Cluster {cid} : {cnt} customers")

    return kmeans

def assign_segments(
        rfm_full         :pd.DataFrame,
        cluster_label_cfg:ClusterLabelConfig, 
        feature_cfg      :FeatureConfig,
) -> pd.DataFrame:
    """
    Map int cluster_ID(from cluster_label in config.yaml) to human readable segment string
    Validate all mapping = to ensure all key must present in config 
    """
    label_map = cluster_label_cfg.labels # mapping 

    # validation
    cluster_id_col  = feature_cfg.cluster_id_column
    segment_col     = feature_cfg.segment_column
    unique_ids      = set(rfm_full[cluster_id_col].unique())
    unmapped_ids    = unique_ids - set(label_map.keys())

    if unmapped_ids:
        raise ModelError(f"Cluster IDs {unmapped_ids} have no label in config.yaml.")
    
    # .map replace each int key with string value 
    rfm_full[segment_col] = rfm_full[cluster_id_col].map(label_map)

    log.info("Segment assignment complete:")
    for segment, count in rfm_full[segment_col].value_counts().items():
        cluster_id = [k for k, v in label_map.items() if v == segment][0]
        log.info(
            f"  [{cluster_id:>2}] {segment:<18}: {count} customers"
        )

    return rfm_full

def run_train_segment(
        rfm_clean     : pd.DataFrame,
        rfm_outlier   : pd.DataFrame,
        outlier_labels: pd.Series,
        cfg           : AppConfig,
) -> Tuple[pd.DataFrame,KMeans,StandardScaler,np.ndarray]:
    
    log.info("Kmeans segmentation pipeline started")
    log.info(f"  Clean customers   : {len(rfm_clean)}")
    log.info(f"  Outlier customers : {len(rfm_outlier)}")
    log.info(f"  n_clusters        : {cfg.model.n_clusters}")
    log.info(f"  RFM columns       : {cfg.features.rfm_columns}")

    # step 1 scale clean RFM features
    log.info("Step1: scaling clean customer feature")
    X_scale,scaler = scale_features(rfm_clean,cfg.features)

    # step 2 train kMeans
    log.info("step 2: training Kmeans")
    kmeans_model = train_Kmeans(X_scale,cfg.model)

    # step 3 assign Kmeans cluster ID to clean customer 
    log.info("Step 3: Assigning KMeans Cluster_IDs to clean customers")
    rfm_clean = rfm_clean.copy()
    rfm_clean["Cluster_ID"] = kmeans_model.labels_

    # step 4 assgin outlier cluster ID 
    log.info("Step 4: Assigning manual Cluster_IDs to outlier customers")
    if not rfm_outlier.empty:
        rfm_outlier = rfm_outlier.copy()
        rfm_outlier["Cluster_ID"] = outlier_labels.values
    else:
        log.info("  No outlier customers — skipping")

    # Step 5: Merge clean + outlier into one DataFrame
    log.info("Step 5: Merging clean and outlier customer sets")
    frames = [rfm_clean]
    if not rfm_outlier.empty:
        frames.append(rfm_outlier)

    rfm_labeled = pd.concat(frames, ignore_index=True)
    log.info(f"  Merged shape: {len(rfm_labeled)} customers")

    # Step 6: Map Cluster_ID integers with Segment strings
    log.info("Step 6: Mapping Cluster_IDs to Segment names")
    rfm_labeled = assign_segments(rfm_labeled, cfg.cluster_labels,cfg.features)

    log.info("KMeans segmentation pipeline complete")
    log.info(f"  Total customers labelled : {len(rfm_labeled)}")
    log.info(f"  KMeans customers         : {len(rfm_clean)}")
    log.info(f"  Outlier customers        : {len(rfm_outlier)}")
    log.info(f"  Unique segments          : {rfm_labeled['Segment'].nunique()}")

    return rfm_labeled, kmeans_model, scaler, X_scale 