# 版本管理约定

## 仓库与远程

- 本地 Git 根目录是 `2K301/`，不是外层“理工开源”目录。
- `origin`：`https://github.com/HLAlwaysonline/TIANHENG-Carcode.git`，个人目标仓库。
- `upstream`：龙邱官方 Gitee 仓库，仅作为上游来源；不要向它推送自己的开发提交。
- 保留现有 `master` 分支和龙邱初始提交，不强推、不覆盖远程历史。

设置远程地址不代表已上传。首次同步前先确认仓库存在并完成本机 GitHub 认证：

```bash
git remote -v
git ls-remote origin
git fetch origin
git log --oneline --graph --decorate --all -20
```

如果远程为空，可以 `git push -u origin master`。如果远程有内容，先比较分支和历史，
不要直接强推，也不要盲目合并无关历史。不要把 Token、密码、私钥写进文档或远程 URL。

## 每次修改

1. 修改前看 `git status`，区分现有改动与本次工作。
2. 一个提交只解决一个明确问题；用户自行写好的代码也先检查差异再提交。
3. 精确添加相关路径，不直接 `git add .` 将生成文件混入。
4. 在提交说明中记录改动目的和验证状态；明确区分本机测试、交叉编译、板端运行、实车验证。
5. 提交后确认工作区状态；只有实际推送成功并核对远程提交后，才报告“已同步 GitHub”。

提交前常用检查：

```bash
git diff --stat
git diff
git diff --cached --stat
git diff --cached --check
```

提交示例：`feat(vision): 增加扫线停止原因`、`fix(host): 修正参数下发`、
`docs(hardware): 更新编码器接线`。不要把未验证代码标记为稳定版。

已推送的错误改动优先用 `git revert <提交号>` 新建撤销提交；先保存未提交工作，
不要使用 `reset --hard` 丢弃代码。经验证后再创建 `sw-v...` / `hw-v...` 发布标签。

## 2026-10-09 本地基线整理

- 收录已有板端应用、Linux 上位机、测试和库/示例修改；保留原作者许可和历史。
- 增加硬件/软件分类导航及生成文件忽略规则，不改运行算法、不搬迁现有源码。
- 本次基线是开发快照，不宣称编译、板端运行或实车通过。
- 整理时 HTTPS Git 缺少认证，GitHub 连接器查询目标仓库返回 404；远程内容及首次推送
  需在授权恢复后核对。404 可能是仓库不存在或当前账号/应用无访问权，不能据此断定仓库不存在。
