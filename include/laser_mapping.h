#ifndef FASTER_LIO_LASER_MAPPING_H
#define FASTER_LIO_LASER_MAPPING_H

#include <livox_ros_driver/CustomMsg.h>
#include <nav_msgs/Path.h>
#include <pcl/filters/voxel_grid.h>
#include <ros/ros.h>
#include <sensor_msgs/PointCloud2.h>
#include <condition_variable>
#include <thread>

#include "imu_processing.hpp"
#include "ivox3d/ivox3d.h"
#include "options.h"
#include "pointcloud_preprocess.h"
#include "plane_tracker.h"


namespace faster_lio {

class LaserMapping {
   public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW;

#ifdef IVOX_NODE_TYPE_PHC
    using IVoxType = IVox<3, IVoxNodeType::PHC, PointType>;
#else
    using IVoxType = IVox<3, IVoxNodeType::DEFAULT, PointType>;
#endif

    // 构造函数
    LaserMapping();
    // 析构函数，释放资源并打印日志
    ~LaserMapping() {
        // 释放指针资源
        scan_down_body_ = nullptr;
        scan_undistort_ = nullptr;
        scan_down_world_ = nullptr;
        // 打印析构日志
        LOG(INFO) << "laser mapping deconstruct";
    }

    // 使用ROS初始化
    bool InitROS(ros::NodeHandle &nh);
    // 不使用ROS初始化
    bool InitWithoutROS(const std::string &config_yaml);

    // 运行激光建图流程
    void Run();

    // 激光雷达和IMU的回调函数
    void StandardPCLCallBack(const sensor_msgs::PointCloud2::ConstPtr &msg);
    void LivoxPCLCallBack(const livox_ros_driver::CustomMsg::ConstPtr &msg);
    void IMUCallBack(const sensor_msgs::Imu::ConstPtr &msg_in);

    // 同步激光雷达和IMU数据包
    bool SyncPackages();

    // MTK接口，自定义观测模型
    void ObsModel(state_ikfom &s, esekfom::dyn_share_datastruct<double> &ekfom_data);
    void ObsModelOurs(state_ikfom &s, esekfom::dyn_share_datastruct<double> &ekfom_data);

    // 发布和保存调试信息
    void PublishPath(const ros::Publisher pub_path);
    void PublishOdometry(const ros::Publisher &pub_odom_aft_mapped);
    void PublishFrameWorld();
    void PublishFrameBody(const ros::Publisher &pub_laser_cloud_body);
    void PublishFrameEffectWorld(const ros::Publisher &pub_laser_cloud_effect_world);
    void Savetrajectory(const std::string &traj_file);

    // 完成建图流程
    void Finish();

   private:
    // 设置时间戳的模板函数
    template <typename T>
    void SetPosestamp(T &out);

    // 将点从身体坐标系转换到世界坐标系
    void PointBodyToWorld(PointType const *pi, PointType *const po);
    void PointBodyToWorld(const common::V3F &pi, PointType *const po);
    void PointBodyLidarToIMU(PointType const *const pi, PointType *const po);

    // 增量式地图构建
    void MapIncremental();
    void MapIncrementalOurs();

    // 在ROS中订阅和发布主题
    void SubAndPubToROS(ros::NodeHandle &nh);

    // 加载参数
    bool LoadParams(ros::NodeHandle &nh);
    bool LoadParamsFromYAML(const std::string &yaml);

    // 打印状态信息
    void PrintState(const state_ikfom &s);

   private:
    // 模块
    IVoxType::Options ivox_options_;
    std::shared_ptr<IVoxType> ivox_;                    // 本地地图的ivox实例
    std::shared_ptr<PointCloudPreprocess> preprocess_;  // 点云预处理
    std::shared_ptr<ImuProcess> p_imu_;                 // IMU处理
    PlaneTracker<PointType> plane_tracker_;            // 平面跟踪器
    bool is_extract_large_planes_;                      // 是否提取大型平面
    int plane_least_inliers_;                          // 平面最小内点数
    float point_to_plane_thresh_;                      // 点到平面阈值
    bool is_incremental_fitting_;                       // 是否增量拟合

    // 本地地图相关
    float det_range_;                                   // 检测范围
    double cube_len_;                                   // 立方体长度
    double filter_size_map_min_;                        // 地图过滤最小尺寸
    bool localmap_initialized_;                         // 本地地图是否初始化

    // 参数
    std::vector<double> extrinT_;                       // 激光雷达-IMU平移变换
    std::vector<double> extrinR_;                       // 激光雷达-IMU旋转变换
    std::string map_file_path_;                         // 地图文件路径

    // 点云数据
    CloudPtr scan_undistort_{new PointCloudType()};   // 去畸变后的扫描数据
    CloudPtr scan_down_body_plane_{new PointCloudType()};
    CloudPtr scan_down_body_other_{new PointCloudType()};
    CloudPtr scan_down_body_{new PointCloudType()};   // 降采样后的身体坐标系中的扫描数据
    CloudPtr scan_down_world_{new PointCloudType()};  // 降采样后的世界坐标系中的扫描数据
    CloudPtr scan_down_world_plane_{new PointCloudType()};
    CloudPtr scan_down_world_other_{new PointCloudType()};
    std::vector<PointVector> nearest_points_;         // 当前扫描的最近点
    common::VV4F corr_pts_;                           // 内点
    common::VV4F corr_norm_;                          // 内点平面法线
    pcl::VoxelGrid<PointType> voxel_scan_;            // 当前扫描的体素滤波器
    std::vector<float> residuals_;                    // 点到平面残差
    std::vector<bool> point_selected_surf_;           // 选择的点
    common::VV4F plane_coef_;                         // 平面系数

    // ROS发布和订阅相关
    ros::Subscriber sub_pcl_;
    ros::Subscriber sub_imu_;
    ros::Publisher pub_laser_cloud_world_;
    ros::Publisher pub_laser_cloud_body_;
    ros::Publisher pub_laser_cloud_effect_world_;
    ros::Publisher pub_odom_aft_mapped_;
    ros::Publisher pub_path_;

    std::mutex mtx_buffer_;
    std::deque<double> time_buffer_;
    std::deque<PointCloudType::Ptr> lidar_buffer_;
    std::deque<sensor_msgs::Imu::ConstPtr> imu_buffer_;
    nav_msgs::Odometry odom_aft_mapped_;

    // 选项
    bool time_sync_en_;                                // 时间同步使能
    double timediff_lidar_wrt_imu_;                    // 激光雷达相对于IMU的时间差
    double last_timestamp_lidar_;                      // 最后一个激光雷达时间戳
    double lidar_end_time_;                            // 激光雷达结束时间
    double last_timestamp_imu_;                        // 最后一个IMU时间戳
    double first_lidar_time_;                          // 第一个激光雷达时间
    bool lidar_pushed_;                                // 激光雷达数据是否已推送

    // 统计和标志
    int scan_count_;                                   // 扫描计数
    int publish_count_;                                // 发布计数
    bool flg_first_scan_;                              // 第一个扫描标志
    bool flg_EKF_inited_;                              // EKF初始化标志
    int pcd_index_;                                    // PCD索引
    double lidar_mean_scantime_;                       // 激光雷达平均扫描时间
    int scan_num_;                                     // 扫描编号
    bool timediff_set_flg_;                            // 时间差设置标志
    int effect_feat_num_;                              // 有效特征数
    int frame_num_;                                    // 帧数

    // EKF输入和输出
    common::MeasureGroup measures_;                    // 同步IMU和激光雷达扫描
    esekfom::esekf<state_ikfom, 12, input_ikfom> kf_;  // EKF滤波器
    state_ikfom state_point_;                          // EKF当前状态
    vect3 pos_lidar_;                                  // 激光雷达位置（EKF更新后）
    common::V3D euler_cur_;                            // 当前旋转（欧拉角）
    bool extrinsic_est_en_;                            // 外部参数估计使能

    // 调试显示/保存
    bool run_in_offline_;                              // 离线运行标志
    bool path_pub_en_;                                 // 路径发布使能
    bool scan_pub_en_;                                 // 扫描发布使能
    bool dense_pub_en_;                                // 密集发布使能
    bool scan_body_pub_en_;                            // 扫描身体坐标系发布使能
    bool scan_effect_pub_en_;                          // 扫描效果世界坐标系发布使能
    bool pcd_save_en_;                                 // PCD保存使能
    bool runtime_pos_log_;                             // 运行时位置日志
    int pcd_save_interval_;                            // PCD保存间隔
    bool path_save_en_;                                // 路径保存使能
    std::string dataset_;                              // 数据集

    PointCloudType::Ptr pcl_wait_save_;                // 调试保存
    nav_msgs::Path path_;                              // 路径
    geometry_msgs::PoseStamped msg_body_pose_;         // 身体姿态消息
};

}  // namespace faster_lio

#endif  // FASTER_LIO_LASER_MAPPING_H

