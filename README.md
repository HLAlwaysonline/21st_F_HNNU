# TIANHENG-Carcode

龙邱 2K301 智能车开发工程：C++ 板端视觉、驱动及 Linux 调试上位机。

用于存放天衡领航的软件代码及硬件 PCB 版本。

目标仓库：<https://github.com/HLAlwaysonline/TIANHENG-Carcode>。

## 硬件与软件分类

| 分类 | 入口 | 内容 |
|---|---|---|
| 硬件 | [hardware/](hardware/README.md) | 硬件配置、引脚接线、原理图/PCB/BOM 归档规则 |
| 软件 | [software/](software/README.md) | 板端程序、Linux 上位机、驱动与测试导航 |
| 版本管理 | [docs/version-control.md](docs/version-control.md) | 提交、同步、回退及验证记录约定 |
| 开发约定 | [AGENTS.md](AGENTS.md) | 协作方式、平台约束与开发路线 |

本次采用分类导航，现有源码仍位于 `Loongson_2K300_301_LIB/` 和
`Tools_host_linux/`，不搬动构建目录、不改变源码路径。硬件设计源文件尚未收录，
不能把下面的厂商示意图当作本车完整原理图。

当前代码基线记录了已有开发成果，不代表所有功能已经编译、板端或实车验收。
`AGENTS.md` 中部分历史描述与当前代码可能不同，功能实现以源码和本次验证记录为准。

工具链与依赖库完整保存在 `Loongson_2K300_301_LIB/tools/`，包括原始压缩包和
解压后的交叉编译器、OpenCV、ncnn、AprilTag、FFmpeg。克隆后根据本机位置调整
构建路径；参考 [工具链说明](software/toolchain.md)。

## 上游来源与许可

基于 [龙邱官方开源库](https://gitee.com/lq-tech/Loongson_2k300_301_Library)
开发，保留原始 Git 历史、版权说明及 [LICENSE](LICENSE)。理工开源工程仅在本地旁边
作为参考，不纳入此仓库。以下为保留的上游说明。

---

![longqiu](./MD_Image/longqiu.png)

# 龙邱科技 龙芯2k301核心板软件开源库

## 1- 简介
`Loongson_2k300_301_Library-V2.1.0`库，针对龙邱科技 龙芯2k301核心板常用外设资源和龙邱产品模块移植驱动例程，以方便参加智能车竞赛和使用我们产品的人入门学习使用，2k301和2k300基本上可以通用，仅内存形式不同、龙邱核心板与久久派引出引脚个别有所不同，故相关视频教程依旧可以参考龙邱2K300的。

工程默认使用开发环境为`Linux`系统下 ，可以使用`Ubuntu`或`WSL`，软件可使用`VScode`，请自行修改工程路径相关配置。

## 2- 开发环境

- 硬件平台：[龙邱龙芯2k301核心板](https://item.taobao.com/item.htm?id=1010690276497)

<img src="./MD_Image/image-%E9%BE%99%E8%8A%AF2k0301.png" alt="e623eb8145ee0237196290a5153ee2e1" style="zoom: 15%;" />

如需了解龙芯久久派拓展版相关信息，可点击链接：[龙芯久久派拓展板](https://item.taobao.com/item.htm?id=1010690276497)了解详情。

<img src="./MD_Image/image-2K301%E6%8B%93%E5%B1%95%E6%9D%BF.png" alt="4d1821901fe89cf6e3704ac20d2f5be4" style="zoom:35%;" />

- 开发及编辑环境 `Ubuntu`+`VScode 1.93` 以上

## 3- 使用说明

1. 安装`Ubuntu`或`WSL`并安装`VScode`环境
2. 下载或克隆库，本链接或购买产品的附赠资料中
3. 打开软件导入工程，参考其他地方的教程手册以及B站相关的视频。
4. 项目介绍：
   - <font color="red">`LQ_ls2k301_LIB_V2.1.0`</font>是更新后的不带有测试例程的项目工程
   - <font color="red">`根据龙邱2k301核心板的引脚资源分配.xlsx`</font>是根据拓展板写的引脚资源分配表格
   - 其他详细教程内容可在B站查看相关教程：[龙邱科技的个人空间-龙邱科技个人主页-哔哩哔哩视频](https://space.bilibili.com/95313236)

## 4- 更新日志

   1. 更新内容 详见工程目录下的**历史版本更新记录.txt**文件

## 5-相关资料

- 21智能车走马观碑龙芯组别极轻量级分类模型训练开源文件NCNN模型推理资料链接: https://pan.baidu.com/s/1Yz7P73Ag9T31zfgbtxE6cA 提取码: tihd
- 龙邱UDP_串口调试助手_LoongLiteTool（推荐龙芯图传调试使用 ） 链接: https://pan.baidu.com/s/1U47VfqdUgdESQEtqcL7plg 提取码: lqkj
- 久久派升级资料 链接: https://pan.baidu.com/s/1rmMKmugk7zG4tMu-zrTjKA?pwd=kbm2 提取码: kbm2
- 龙芯 2k301 板卡系统恢复资料 链接: https://pan.baidu.com/s/1qrdpp2M4RvcMFNsJYyTi7w 提取码: sq1e
- 第21届全国大学生智能车竞赛---走马观碑组技术手册 https://blog.csdn.net/longqiu_LQ/article/details/156275409
- 第21届智能汽车竞赛龙芯免费芯片申请函模板 https://pan.baidu.com/s/5L6d9CGmWGV-93EjFTYcudQ

##  5-其他核心板类开源库

   龙邱-核心板类开源库百度网盘链接：[https://pan.baidu.com/s/1exDJTBU4HdRVE5ne6-5LCA](https://gitee.com/link?target=https%3A%2F%2Fpan.baidu.com%2Fs%2F1exDJTBU4HdRVE5ne6-5LCA) 提取码：7sa3

   其他开源库，陆续整理中。。。后续也会同步gitee

## 6-关于资讯

   其他关于龙邱科技，智能车相关资讯，敬请关注龙邱官方微信公众号：

   ![image-20250218135059980](./MD_Image/%E5%BE%AE%E4%BF%A1%E5%85%AC%E4%BC%97%E5%8F%B7%E4%BA%8C%E7%BB%B4%E7%A0%81.png)

   更多智能车和公司动态信息、文章会在此发布！




----




#### 特技

1.  使用 Readme\_XXX.md 来支持不同的语言，例如 Readme\_en.md, Readme\_zh.md
2.  Gitee 官方博客 [blog.gitee.com](https://blog.gitee.com)
3.  你可以 [https://gitee.com/explore](https://gitee.com/explore) 这个地址来了解 Gitee 上的优秀开源项目
4.  [GVP](https://gitee.com/gvp) 全称是 Gitee 最有价值开源项目，是综合评定出的优秀开源项目
5.  Gitee 官方提供的使用手册 [https://gitee.com/help](https://gitee.com/help)
6.  Gitee 封面人物是一档用来展示 Gitee 会员风采的栏目 [https://gitee.com/gitee-stars/](https://gitee.com/gitee-stars/)
