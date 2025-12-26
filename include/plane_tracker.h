#pragma once

#include <vector>
#include <list>
#include <glog/logging.h>
#include <pcl/visualization/pcl_visualizer.h>
#include <pcl/search/kdtree.h>
#include <visualization_msgs/Marker.h>
#include <visualization_msgs/MarkerArray.h>
#include <geometry_msgs/PolygonStamped.h>
#include <geometry_msgs/Point32.h>
#include <ros/node_handle.h>
#include "sac_model_plane.h"
#include "ransac.h"
//#include "timer.h"



template<class PointType>
class PlaneTracker {
  public:
    // 定义一个类型别名，指向点云的智能指针
    using PointCloudPtr = typename pcl::PointCloud<PointType>::Ptr;
    
    // 构造函数，默认最大平面数量为5
    explicit PlaneTracker(int n_max_planes = 5);
    
    // 提取大平面，可以接受不同形式的初始位姿估计
    void ExtractLargePlanes(PointCloudPtr, float *rpyxyz_wl_init_guess = nullptr);

    void ExtractLargePlanes(PointCloudPtr, Eigen::Vector3f *t_wl_init_guess = nullptr,
                            Eigen::Quaternionf *q_wl_init_guess = nullptr);

    void ExtractLargePlanes(PointCloudPtr, Eigen::Matrix4f *T_wl_init_guess = nullptr);

    // 设置当前转换，接受不同形式的位姿
    void SetCurrTransWl(float *rpyxyz_wl);
    
    void SetCurrTransWl(Eigen::Vector3f &t_wl, Eigen::Quaternionf &q_wl);
    
    // 转换当前平面，提供转换矩阵及其逆矩阵
    void TransCurrPlanes(Eigen::Matrix4f &trans, Eigen::Matrix4f &trans_inv);

    // 设置平面最少内点数
    void SetPlaneLeastInliers(int n_least_inliers);
    
    // 设置是否进行增量拟合
    inline void SetIncrementalFitting(bool is_incremental_fitting) {
        is_incremental_fitting_ = is_incremental_fitting;
    }

    // 获取平面数量
    inline int NumPlanes() const { return all_planes_world_.size(); }
    
    // 获取最后检测到的平面
    inline std::vector<PlaneWithCentroid> &LastPlanes() { return all_planes_world_; }
    
    // 获取当前平面点云
    inline PointCloudPtr CurrCloudPlane() { return curr_cloud_plane_; }
    
    // 获取当前非平面点云
    inline PointCloudPtr CurrCloudOther() { return curr_cloud_other_; }
  
  private:
    // 平面最少点数
    int n_least_points_on_a_plane_;
    // 最大平面数量
    int n_max_planes_;
    // 是否进行增量拟合
    bool is_incremental_fitting_;
    
    // 当前点云
    PointCloudPtr curr_cloud_;
    // 当前平面点云
    PointCloudPtr curr_cloud_plane_;
    // 当前非平面点云
    PointCloudPtr curr_cloud_other_;
    
    // 当前平面（局部坐标系）
    std::vector<PlaneWithCentroid> curr_planes_local_;
    // 所有平面（世界坐标系）
    std::vector<PlaneWithCentroid> all_planes_world_;
    
    // 角度阈值常量
    static const double kAngleEpsilon;
};


// 角度阈值，判断两个平面之间的角度是否足够小，这里设定为 3 度的弧度值
template<class PointType>
const double PlaneTracker<PointType>::kAngleEpsilon = std::sin(3 * M_PI / 180);


// PlaneTracker类的构造函数，用于创建PlaneTracker对象并初始化其成员变量
template<class PointType>
PlaneTracker<PointType>::PlaneTracker(int n_max_planes /* = 5*/) 
        : n_least_points_on_a_plane_(-1)          // 初始化私有成员变量，表示一个平面至少需要的点数，-1可能表示未设置
        , n_max_planes_(n_max_planes)             // 初始化私有成员变量，表示最大平面数量，默认值为5
        , is_incremental_fitting_(false)          // 初始化私有成员变量，表示是否进行增量拟合，默认不进行
        , curr_cloud_plane_(nullptr)              // 初始化私有成员变量，指向当前平面点云的指针，默认为空
        , curr_cloud_other_(nullptr)              // 初始化私有成员变量，指向当前非平面点云的指针，默认为空
{
    // 使用智能指针reset方法初始化私有成员变量curr_cloud_，指向一个新的pcl::PointCloud<PointType>对象
    // 这表示初始化当前处理的点云为空点云
    curr_cloud_.reset(new pcl::PointCloud<PointType>());
}

// ExtractLargePlanes函数声明，用于从点云中提取大型平面
// pc: 指向输入点云的指针
// rpyxyz_wl_init_guess: 指向初始变换估计的浮点数数组，默认为nullptr
template<class PointType>
void PlaneTracker<PointType>::ExtractLargePlanes(PointCloudPtr pc,
                        float *rpyxyz_wl_init_guess/* = nullptr*/) {
    // 检查是否启用增量拟合
    if (!is_incremental_fitting_) {
        // 如果没有启用增量拟合，则调用另一个重载的ExtractLargePlanes函数
        // 传入nullptr作为变换矩阵的指针
        ExtractLargePlanes(pc, (Eigen::Matrix4f *) nullptr);
        return; // 结束当前函数的执行
    }
    // 断言检查，确保在使用增量拟合时提供了初始估计
    LOG_ASSERT(rpyxyz_wl_init_guess != nullptr) <<
             "Please provide initial guess if using incremental fitting."; // 如果未提供，则记录日志并断言失败

    // 创建一个Eigen::Affine3f对象用于存储从初始估计得到的变换矩阵
    Eigen::Affine3f T_w_lnp1;
    // 使用pcl::getTransformation函数从rpyxyz_wl_init_guess数组中提取旋转和平移信息
    // 并将其转换为变换矩阵T_w_lnp1
    pcl::getTransformation(rpyxyz_wl_init_guess[3], rpyxyz_wl_init_guess[4], rpyxyz_wl_init_guess[5], // 旋转（欧拉角）
                           rpyxyz_wl_init_guess[0], rpyxyz_wl_init_guess[1], rpyxyz_wl_init_guess[2], // 平移
                           T_w_lnp1);
    // 调用另一个重载的ExtractLargePlanes函数，传入点云和变换矩阵的指针
    ExtractLargePlanes(pc, &(T_w_lnp1.matrix()));
}


// ExtractLargePlanes函数的重载版本，用于从点云中提取大型平面
// pc: 指向输入点云的指针
// t_wl_init_guess: 指向初始平移估计的Eigen::Vector3f指针，默认为nullptr
// q_wl_init_guess: 指向初始旋转估计的Eigen::Quaternionf指针，默认为nullptr
template<class PointType>
void PlaneTracker<PointType>::ExtractLargePlanes(PointCloudPtr pc,
                        Eigen::Vector3f *t_wl_init_guess/* = nullptr*/,
                        Eigen::Quaternionf *q_wl_init_guess/* = nullptr*/) {
    // 检查是否启用增量拟合
    if (!is_incremental_fitting_) {
        // 如果没有启用增量拟合，则调用另一个重载的ExtractLargePlanes函数
        // 传入nullptr作为变换矩阵的指针
        ExtractLargePlanes(pc, (Eigen::Matrix4f *) nullptr);
        return; // 结束当前函数的执行
    }
    // 断言检查，确保在使用增量拟合时提供了初始估计的平移和旋转
    LOG_ASSERT(t_wl_init_guess != nullptr && q_wl_init_guess != nullptr) <<
             "Please provide initial guess if using incremental fitting."; // 如果未提供，则记录日志并断言失败

    // 创建一个单位矩阵作为初始变换矩阵
    Eigen::Matrix4f trans = Eigen::Matrix4f::Identity();
    // 将初始旋转估计转换为旋转矩阵，并填充到变换矩阵的前3x3部分
    trans.template block<3, 3>(0, 0) = q_wl_init_guess->toRotationMatrix();
    // 将初始平移估计填充到变换矩阵的第4列
    trans.template block<3, 1>(0, 3) = *t_wl_init_guess;
    // 调用另一个重载的ExtractLargePlanes函数，传入点云和变换矩阵的指针
    ExtractLargePlanes(pc, &trans);
}


// ExtractLargePlanes函数的重载版本，用于从点云中提取大型平面
// pc: 指向输入点云的指针
// T_wl_init_guess: 指向初始变换矩阵估计的Eigen::Matrix4f指针，默认为nullptr
template<class PointType>
void PlaneTracker<PointType>::ExtractLargePlanes(PointCloudPtr pc,
                        Eigen::Matrix4f *T_wl_init_guess/* = nullptr*/) {
    // 断言检查，确保至少需要的点数大于0
    LOG_ASSERT(n_least_points_on_a_plane_ > 0) <<
         "illegal n_least_points_on_a_plane_: " << n_least_points_on_a_plane_;
    // 将输入点云复制到当前处理的点云curr_cloud_
    pcl::copyPointCloud(*pc, *curr_cloud_);
    // 记录原始点云的大小
    size_t original = curr_cloud_->size();

    // 存储初始平面估计的向量
    std::vector<PlaneWithCentroid> planes_init_guess;
    // 如果启用了增量拟合并且最后一个平面集合不为空
    if (is_incremental_fitting_ && !LastPlanes().empty()) {
        // 断言检查，确保在使用增量拟合时提供了初始变换矩阵估计
        LOG_ASSERT(T_wl_init_guess != nullptr) <<
             "Please provide initial guess if using incremental fitting.";
        // 计算初始平面估计
        for (auto &plane_world : all_planes_world_) {
            PlaneWithCentroid plane_lnp1;
            // 使用变换矩阵更新平面系数
            for (int i = 0; i < 4; ++i) {
                plane_lnp1.coef[i] = plane_world.coef[0] * (*T_wl_init_guess)(0, i) + plane_world.coef[1] * (*T_wl_init_guess)(1, i) +
                                     plane_world.coef[2] * (*T_wl_init_guess)(2, i) + plane_world.coef[3] * (*T_wl_init_guess)(3, i);
            }
            // 将计算得到的平面估计添加到向量中
            planes_init_guess.template emplace_back(plane_lnp1);
        }
    }

    // 定义RANSAC采样的样本大小
    constexpr int kSampleSize = 3;
    // 定义RANSAC模型为平面模型
    using RansacModel = SampleConsensusModelPlane<PointType, kSampleSize>;
    // 创建RANSAC模型的智能指针
    typename RansacModel::Ptr model_plane(new RansacModel(curr_cloud_));
    // 创建RANSAC算法的实例，并设置最大平面数量和最少点数
    RansacWithPca<RansacModel> ransac(model_plane, n_max_planes_, n_least_points_on_a_plane_);
    
    // 设置RANSAC算法的距离阈值
    ransac.SetDistanceThreshold(0.1);
    
    // 根据样本大小设置不同的迭代次数和搜索方法
    if (kSampleSize > 3) {
        typename pcl::search::Search<PointType>::Ptr tree(new pcl::search::KdTree<PointType>);
        tree->setInputCloud(curr_cloud_);
        ransac.GetSampleConsensusModel()->SetSamplesMaxDist(10, tree);
        ransac.setMaxIterations(20);
    } else {
        ransac.setMaxIterations(300);
    }
    // 使用初始平面估计运行RANSAC算法
    ransac.ComputeModel(planes_init_guess);
    
    // 获取所有平面模型的系数
    curr_planes_local_ = ransac.AllModelsCoef();
    // 获取平面内点的点云
    curr_cloud_plane_ = ransac.GetSampleConsensusModel()->GetInliersCloud();
    // curr_cloud_现在包含剩余的点
    curr_cloud_other_ = curr_cloud_;
}


// SetCurrTransWl函数声明，用于设置当前帧到世界坐标系的变换
// rpyxyz_wl: 指向包含旋转和平移信息的浮点数数组
template <class PointType>
void PlaneTracker<PointType>::SetCurrTransWl(float *rpyxyz_wl) {
    // 创建一个Eigen::Affine3f对象用于存储变换矩阵
    Eigen::Affine3f trans;
    // 使用pcl库的getTransformation函数计算变换矩阵
    // rpyxyz_wl数组包含平移(x, y, z)和旋转(roll, pitch, yaw)信息
    pcl::getTransformation(rpyxyz_wl[3], rpyxyz_wl[4], rpyxyz_wl[5], rpyxyz_wl[0],
                           rpyxyz_wl[1], rpyxyz_wl[2], trans);

    // 调用TransCurrPlanes函数，应用变换矩阵到当前平面
    // trans.matrix()是当前帧到世界坐标系的变换矩阵
    // trans.inverse().matrix()是从世界坐标系到当前帧的逆变换矩阵
    TransCurrPlanes(trans.matrix(), trans.inverse().matrix());
}

// SetCurrTransWl函数的重载版本，用于设置当前帧到世界坐标系的变换
// t_wl: 指向包含平移信息的Eigen::Vector3f对象
// q_wl: 指向包含旋转信息的Eigen::Quaternionf对象
template <class PointType>
void PlaneTracker<PointType>::SetCurrTransWl(Eigen::Vector3f &t_wl,
                                             Eigen::Quaternionf &q_wl) {
    // 初始化一个4x4的单位变换矩阵
    Eigen::Matrix4f trans = Eigen::Matrix4f::Identity();
    // 将旋转部分设置为q_wl对应的旋转矩阵
    trans.template block<3, 3>(0, 0) = q_wl.toRotationMatrix();
    // 将平移部分设置为t_wl
    trans.template block<3, 1>(0, 3) = t_wl;

    // 计算逆变换矩阵的旋转部分，即q_wl的共轭旋转矩阵
    Eigen::Matrix3f R_inv = q_wl.conjugate().toRotationMatrix();
    // 计算逆变换矩阵的平移部分，即负的旋转矩阵与平移向量的乘积
    Eigen::Vector3f t_inv = -(R_inv * t_wl);
    // 初始化一个4x4的单位逆变换矩阵
    Eigen::Matrix4f trans_inv = Eigen::Matrix4f::Identity();
    // 将逆变换矩阵的旋转部分设置为R_inv
    trans_inv.template block<3, 3>(0, 0) = R_inv;
    // 将逆变换矩阵的平移部分设置为t_inv
    trans_inv.template block<3, 1>(0, 3) = t_inv;

    // 调用TransCurrPlanes函数，应用变换矩阵和逆变换矩阵到当前平面
    TransCurrPlanes(trans, trans_inv);
}

// TransCurrPlanes函数声明，用于将当前平面集合从局部坐标系转换到世界坐标系
// trans: 指向4x4变换矩阵的Eigen::Matrix4f对象
// trans_inv: 指向4x4逆变换矩阵的Eigen::Matrix4f对象
template <class PointType>
void PlaneTracker<PointType>::TransCurrPlanes(Eigen::Matrix4f &trans, Eigen::Matrix4f &trans_inv) {
    // 如果启用了增量拟合，清除旧平面以避免重复
    if (is_incremental_fitting_) {
        all_planes_world_.clear();
    }
    // 创建一个新平面向量，用于存储转换后的平面
    std::vector<PlaneWithCentroid> new_planes;

    // 遍历当前局部坐标系中的每个平面
    for (auto &local_plane : curr_planes_local_) {
        PlaneWithCentroid world_plane;
        // 使用逆变换矩阵将平面系数从局部坐标系转换到世界坐标系
        for (int i = 0; i < 4; ++i) {
            world_plane.coef[i] = local_plane.coef[0] * trans_inv(0, i) + local_plane.coef[1] * trans_inv(1, i) +
                                  local_plane.coef[2] * trans_inv(2, i) + local_plane.coef[3] * trans_inv(3, i);
        }
        // 使用变换矩阵将平面质心从局部坐标系转换到世界坐标系
        for (int i = 0; i < 3; ++i) {
            world_plane.centroid[i] = trans(i, 0) * local_plane.centroid[0] + trans(i, 1) * local_plane.centroid[1] +
                                      trans(i, 2) * local_plane.centroid[2] + trans(i, 3);
        }
        // 将转换后的平面添加到新平面向量中
        new_planes.emplace_back(world_plane);
    }
    
    // 将新平面插入到世界平面集合的开始位置
    all_planes_world_.insert(all_planes_world_.begin(),
                             new_planes.begin(), new_planes.end());

    // 如果世界平面集合的大小超过了最大平面数，移除多余的平面
    while (all_planes_world_.size() > n_max_planes_) {
        all_planes_world_.pop_back();
    }
}

// SetPlaneLeastInliers函数声明，用于设置识别平面所需的最小内点数
// n_least_inliers: 识别平面所需的最小内点数
template <class PointType>
void PlaneTracker<PointType>::SetPlaneLeastInliers(int n_least_inliers) {
    // 断言检查，确保提供的最小内点数大于0
    LOG_ASSERT(n_least_inliers > 0);
    // 设置类成员变量n_least_points_on_a_plane_为提供的最小内点数
    n_least_points_on_a_plane_ = n_least_inliers;
}

